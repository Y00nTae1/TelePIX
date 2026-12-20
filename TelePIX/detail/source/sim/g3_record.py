"""Collect approved G3 expert attempts with a staging and commit protocol."""
from argparse import Namespace
from collections import Counter
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_STORED, ZipFile

from PIL import Image

from sim.g3_raw import attempt_status, attempts_for, committed_for, inspect_attempt, require
from sim.g3_split import (COLLECT_BLOCKS, digest, distribution, load_placements, make_plan, read_json,
                          validate_executable, write_json)
from tools.check_g2 import Attempt


RUNTIME_FILES = ("sim/*.py", "tools/check_g2.py", "tools/prepare_assets.py",
                 "tools/check_g3.py", "configs/g*.json")
PHYSICS_FILES = ("artifacts/g1/assets/**/*", "artifacts/g1/generated/a0912.xml",
                 "artifacts/g1/generated/*.stl")


def revision(root):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def file_hashes(root, patterns):
    return {path.relative_to(root).as_posix(): digest(path)
            for pattern in patterns for path in sorted(root.glob(pattern)) if path.is_file()}


def verified_pair(worktree, source):
    require(source != worktree and source not in worktree.parents and worktree not in source.parents,
            "Physics needs a separate worktree outside the source checkout")
    commit = revision(source)
    require(commit == revision(worktree), "Physics worktree must match the current source commit")
    code = file_hashes(source, RUNTIME_FILES)
    require(code == file_hashes(worktree, RUNTIME_FILES), "Physics runtime differs from source")
    # An old or dirty worker must not execute even long enough to inspect a binding.
    # Worktrees can have different Git newline filters. Match committed content
    # modulo EOL, while requiring identical runtime bytes in both active trees.
    with ZipFile(BytesIO(subprocess.check_output(
            ["git", "archive", "--format=zip", commit, "sim", "tools", "configs"], cwd=source))) as archive:
        for name in code:
            require((source / name).read_bytes().replace(b"\r\n", b"\n")
                    == archive.read(name).replace(b"\r\n", b"\n"), f"Uncommitted physics runtime {name}")
    return commit, code


def verify_physics(root, worktree, source, *, bind=False, validate_only=False):
    require(root.is_absolute() and worktree.is_absolute() and source.is_absolute(), "Expected absolute paths")
    commit, code = verified_pair(worktree, source)
    assets = file_hashes(source, PHYSICS_FILES)
    require(any(name.endswith("a0912.xml") for name in assets) and len(assets) > 30,
            "Physics input assets were not copied")
    require(assets == file_hashes(worktree, PHYSICS_FILES), "Isolated physics assets changed")
    binding = root / "physics-copy.json"
    hashes = read_json(root / "plan-hashes.json")
    require(set(hashes) == {"placements.json", "config.json", "split-summary.json", "test-reservation.json"}
            and all(digest(root / name) == h for name, h in hashes.items())
            and read_json(root / "config.json") == read_json(source / "configs/g3.json"),
            "Fixed allocation or configuration changed")
    with TemporaryDirectory() as scratch:
        allocation = Path(scratch) / "regenerated"
        make_plan(source / "configs/g3.json", allocation)
        require(read_json(allocation / "plan-hashes.json") == hashes, "Unapproved placement schedule")
    record = {"commit": commit, "runtime": code, "assets": assets, "worktree": str(worktree),
              "source": str(source), "plan_sha256": digest(root / "plan-hashes.json"), "writer_version": 2}
    if binding.exists():
        require(read_json(binding) == record, "Legacy or mismatched physics binding")
    else:
        require((bind or validate_only) and not any((root / part).exists() for part in ("staging", "raw", "blocks")),
                "Missing physics binding for an existing collection")
        if not validate_only:
            write_json(binding, record)
    return record


@contextmanager
def writer_lock(root):
    """Use an OS lock that the kernel releases on process exit."""
    path = root / "writer.lock"
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("A dataset writer owns this output root") from error
        else:
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("A dataset writer owns this output root") from error
        if not path.stat().st_size:
            stream.write(b"x")
            stream.flush()
        yield


class CollectorAttempt(Attempt):
    def __init__(self, args, row, run_id, attempt_id):
        self.placement_record = row
        self.image_archive = None
        self.image_hashes = {}
        self.ledger_seq = 0
        try:
            super().__init__(args, row["id"], row["goal"], run_id, attempt_id,
                             placement_override=(*validate_executable(row), row["variant"], row["seed"]))
        except BaseException:
            self.close_archive()
            raise

    def report(self):
        self.meta.update(placement_record=self.placement_record, policy_mode="EXPERT",
                         model_decision="NOT_IMPLEMENTED", model_checkpoint=None)
        super().report()

    def store_png(self, name, rgb, *, once=False):
        if name in self.image_hashes:
            if not once:
                raise ValueError(f"Duplicate event PNG {name}")
            return
        if self.image_archive is None:
            self.image_archive = ZipFile(self.out / "frames.zip", "x", ZIP_STORED)
        with BytesIO() as stream:
            Image.fromarray(rgb).save(stream, format="PNG")
            png = stream.getvalue()
        self.image_archive.writestr(name, png)
        self.image_hashes[name] = hashlib.sha256(png).hexdigest()

    def close_archive(self):
        if self.image_archive is not None:
            self.image_archive.close()
            self.image_archive = None
            write_json(self.out / "frame-hashes.json", self.image_hashes)

    def emit(self, name, data):
        self.ledger_seq += 1
        if name == "command":
            data = {**data, "goal_source": "G3_PLANNED"}
        super().emit(name, {**data, "ledger_seq": self.ledger_seq})

    def get_goal(self):
        require(len(self.capture_ids) == 2, "Destination requested before actual captures")
        return self.placement_record["goal"]

    def close(self, reason="G3 collector stopped"):
        try:
            super().close(reason)
        finally:
            self.close_archive()


def collect_attempt(root, row, commit, recovery_hook=None, *, test_skip_close=False):
    validate_executable(row)
    require(not test_skip_close or root.name.startswith("TEST_ONLY_"),
            "Failure injection requires an isolated TEST_ONLY directory")
    attempt_id = f"{time.time_ns()}-{uuid4().hex}"
    staging = root / "staging" / row["id"]
    final_dir = root / "raw" / row["id"]
    final_dir.mkdir(parents=True, exist_ok=True)
    args = Namespace(config=Path("configs/g1.json"), out=staging, through="F",
                     frames=True, skip_close=test_skip_close, skip_capture=None, capture_timeout=None,
                     second_offset=0.0, record_controls=True, source_commit=commit)
    attempt = CollectorAttempt(args, row, root.name, attempt_id)
    try:
        while attempt.advance():
            if recovery_hook is not None:
                recovery_hook("during-record", attempt)
    finally:
        attempt.close()
    summary = inspect_attempt(attempt.out, row)
    files = {path.name: digest(path) for path in sorted(attempt.out.iterdir()) if path.is_file()}
    final = final_dir / attempt_id
    require(not final.exists(), f"Existing attempt path {final}")
    attempt.out.rename(final)
    if recovery_hook is not None:
        recovery_hook("before-marker", attempt)
    marker_tmp = final / "COMMITTED.tmp"
    write_json(marker_tmp, {"version": 1, "assignment": row["id"], "attempt_id": attempt_id,
                            "files": files, "summary": summary})
    os.rename(marker_tmp, final / "COMMITTED.json")
    if recovery_hook is not None:
        recovery_hook("after-marker", attempt)
    return final


def should_collect(root, row, resume):
    representative = committed_for(root, row)
    attempts = attempts_for(root, row)
    if attempts and not resume:
        raise ValueError(f"{row['id']} already attempted; inspect original attempts and use --resume")
    return representative is None


def summarize_block(root, block, rows):
    summary = {"block": block, "planned": len(rows), "attempts": [], "assignments": []}
    valid_rows = []
    all_episode_ids = set()
    for row in rows:
        attempts = attempts_for(root, row)
        for path in attempts:
            result = path / "result.json"
            if result.is_file() and (episode := read_json(result).get("episode")) is not None:
                require(episode not in all_episode_ids, f"Duplicate actual episode UUID {episode}")
                all_episode_ids.add(episode)
            summary["attempts"].append({"id": row["id"], "path": path.relative_to(root).as_posix(),
                                        "status": attempt_status(path)})
        representative = committed_for(root, row, verify=False)
        if representative is None:
            status = "NOT_RUN" if not attempts else attempt_status(attempts[0])
            summary["assignments"].append({"id": row["id"], "status": status})
            continue
        details = read_json(representative / "COMMITTED.json")["summary"]
        summary["assignments"].append({"id": row["id"], **details})
        if details["eligible"]:
            valid_rows.append(row)
    summary["valid"] = len(valid_rows)
    summary["status_counts"] = dict(Counter(r["status"] for r in summary["assignments"]))
    summary["attempt_status_counts"] = dict(Counter(r["status"] for r in summary["attempts"]))
    summary["planned_distribution"] = distribution(rows)
    summary["eligible_distribution"] = distribution(valid_rows)
    summary["free_bytes_after"] = shutil.disk_usage(root).free
    return summary


def assert_progress(source, block, root):
    raw = subprocess.check_output([sys.executable, "-X", "utf8", "workflow/progress.py", "resume"],
                                  cwd=source, text=True, encoding="utf8")
    state = json.loads(raw)
    require(state["next_stage"] == "G3" and state["gate_state"]["state"] == "IMPLEMENTING",
            "G3 approved implementation phase is required")
    tasks = {task["task"]: task for task in state["current_tasks"]}
    required = ["G3-A", "G3-B"]
    if block == "pilot-paired":
        required.append("G3-C")
    elif block in COLLECT_BLOCKS[2:]:
        required.extend(["G3-C", "G3-D"])
        pilot = root / "pilot-audit.json"
        require(any((source / ev["path"]).resolve() == pilot and digest(pilot) == ev["sha256"]
                    for ev in tasks.get("G3-D", {}).get("evidence", [])),
                "Development collection requires the matching successful Pilot audit")
    for task in required:
        require(tasks.get(task, {}).get("status") == "DONE", f"Collection prerequisite incomplete: {task}")


def reproduction_scope(root, block, reproduce, indices, *, initialize=False):
    mode = root / "pilot-reproduction.json"
    if not reproduce:
        require(not indices and not mode.exists(), "Pilot reproduction and development roots are distinct")
        return None
    require(block in COLLECT_BLOCKS[:2], "Isolated reproduction may run Pilot blocks only")
    selected = sorted(indices or range(10))
    require(len(set(selected)) == len(selected) and all(0 <= i < 10 for i in selected),
            "Pilot reproduction indices must be unique allocated indices")
    expected = {"scope": "ISOLATED_PILOT_REPRODUCTION", "indices": selected,
                "plan_sha256": digest(root / "plan-hashes.json")}
    if initialize and not mode.exists():
        require(block == "pilot-first" and not any((root / kind).exists()
                for kind in ("raw", "staging", "physics-copy.json", "pilot-audit.json", "exports")),
                "Begin Pilot reproduction in a fresh prepared root")
        write_json(mode, expected)
    require(read_json(mode) == expected, "Pilot reproduction scope changed")
    return set(selected)


def run_collection(root, block, resume, worktree=None, source=None, *, reproduce=False, indices=()):
    root = root.resolve()
    if source is None:
        source = Path(__file__).resolve().parents[1]
        worktree = worktree.resolve() if worktree else Path(read_json(root / "physics-copy.json")["worktree"])
        verified_pair(worktree, source)
        command = [sys.executable, "-u", "-m", "tools.check_g3", "collect",
                   "--root", str(root), "--block", block, "--source-repo", str(source)]
        if resume:
            command.append("--resume")
        if reproduce:
            command.append("--reproduce-pilot")
            for index in indices:
                command.extend(["--pilot-index", str(index)])
        environment = os.environ.copy()
        environment["TELEPIX_G3_OUTER_WRITER_PID"] = str(os.getpid())
        return subprocess.call(command, cwd=worktree, env=environment)
    worktree = Path(__file__).resolve().parents[1]
    source = source.resolve()
    require(Path.cwd() == worktree and os.environ.get("TELEPIX_G3_OUTER_WRITER_PID") == str(os.getppid()),
            "Collection worker must be spawned by the source checkout writer")
    with writer_lock(root):
        return collect_locked(root, source, worktree, block, resume, reproduce, indices)


def collect_locked(root, source, worktree, block, resume, reproduce, indices):
    rows = load_placements(root, block)
    if not reproduce:
        assert_progress(source, block, root)
    new = not (root / "physics-copy.json").exists()
    if not new:
        binding = verify_physics(root, worktree, source)
    else:
        # Validate before creating the mode marker or binding.
        verify_physics(root, worktree, source, validate_only=True)
    selected = reproduction_scope(root, block, reproduce, indices, initialize=True)
    if new:
        binding = verify_physics(root, worktree, source, bind=True)
    if selected is not None:
        rows = [row for row in rows if row["index"] in selected]
    started = time.monotonic()
    prior_blocks = COLLECT_BLOCKS[:COLLECT_BLOCKS.index(block)]
    for previous in prior_blocks:
        for row in load_placements(root, previous):
            if selected is None or row["index"] in selected:
                require(committed_for(root, row) is not None, f"Prior block {previous} is incomplete")
    if block in COLLECT_BLOCKS[2:]:
        pilot = read_json(root / "pilot-audit.json")
        require(pilot["expansion_ready"], "Pilot audit did not authorize expansion within the approved plan")
        free = shutil.disk_usage(root).free
        planned_bytes = pilot["capacity"]["projected_remaining_with_audit_bytes"]
        require(free >= planned_bytes, f"Free capacity {free} below measured projection {planned_bytes}")
    for row in rows:
        if should_collect(root, row, resume):
            hook = None
            if os.environ.get("TELEPIX_TEST_ONLY_SYNC"):
                require(reproduce and root.name.startswith("TEST_ONLY_") and selected == {0},
                        "Synchronization is restricted to isolated Pilot index 0")
                from sim.g3_recovery import sync_recording
                hook = sync_recording(root)
            path = collect_attempt(root, row, binding["commit"], hook)
            print(json.dumps({"assignment": row["id"], "attempt": str(path),
                              **read_json(path / "COMMITTED.json")["summary"]}), flush=True)
    summary = summarize_block(root, block, rows)
    summary["block_wall_seconds"] = time.monotonic() - started
    report = root / "blocks" / f"{block}-{time.time_ns()}.json"
    report.parent.mkdir(exist_ok=True)
    write_json(report, summary)
    print(json.dumps({"summary": str(report), "status_counts": summary["status_counts"]}), flush=True)
    return 0
