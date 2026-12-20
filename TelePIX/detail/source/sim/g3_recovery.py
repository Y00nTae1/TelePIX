"""TEST_ONLY process-death, duplicate-writer and export recovery checks."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from sim.g3_raw import attempt_status, attempts_for, committed_for, ledger, require
from sim.g3_split import digest, load_placements, read_json, write_json


KILL = {"during-record": 91, "before-marker": 92, "after-marker": 93}


def subprocess_probe(directory, key, command, cwd, expected):
    logs = directory / key
    logs.mkdir(parents=True)
    started = time.time()
    with (logs / "stdout.log").open("xb") as out, (logs / "stderr.log").open("xb") as err:
        process = subprocess.Popen(command, cwd=cwd, stdout=out, stderr=err, stdin=subprocess.DEVNULL)
        write_json(logs / "start.json", {"pid": process.pid, "time": started, "argv": command, "cwd": str(cwd)})
        code = process.wait()
    evidence = {"pid": process.pid, "start": started, "end": time.time(), "exit_code": code,
                "expected": expected, "argv": command, "cwd": str(cwd)}
    write_json(logs / "exit.json", evidence)
    require(code == expected, f"{key} expected exit {expected}, got {code}; logs {logs}")
    return evidence


def fixture_child(root, scenario):
    from sim.g3_record import collect_attempt, revision, should_collect, writer_lock

    require(root.name.startswith("TEST_ONLY_") and Path.cwd() == Path(__file__).resolve().parents[1],
            "Recovery child requires the isolated TEST_ONLY output and physics worktree")
    plan = read_json(root / "assignment.json")
    require(plan["split"] == "pilot" and plan["block"] == "pilot-first",
            "Recovery fixture requires an approved Pilot-first assignment")
    with writer_lock(root):
        if should_collect(root, plan, resume=(scenario in ("resume", "lock"))):
            def stop(point, attempt):
                if point == scenario and (point != "during-record" or attempt.env.tick >= 75):
                    print(json.dumps({"intentional_process_exit": scenario, "pid": os.getpid(),
                                      "attempt": attempt.meta["attempt"], "tick": attempt.env.tick}), flush=True)
                    os._exit(KILL[scenario])

            collect_attempt(root, plan, revision(Path.cwd()), stop, test_skip_close=(scenario == "physical-fail"))
        else:
            print("Resume preserved completed attempt", flush=True)


def export_child(root, target, mode):
    from sim.g3_dataset import export_policy, load_policy, references

    require(target.parent.name.startswith("TEST_ONLY_"), "Export recovery requires isolated TEST_ONLY output")
    if mode == "verify":
        metadata = read_json(target / "COMMITTED.json")
        require(metadata["writer_pid"] != os.getpid(), "Rebuilt export must reload in a new process")
        dataset = load_policy(target / "A" / "pilot", "A", "pilot")
        last = dataset[len(dataset) - 1]
        require(len(dataset) == metadata["frames"] and tuple(last["action"].shape) == (7,),
                "Rebuilt export could not be reloaded")
        print(json.dumps({"reloaded_rows": len(dataset), "pid": os.getpid()}), flush=True)
        return
    episode = next(item for item in references(root, "pilot") if item[2]["eligible"])
    result = export_policy(target, root, "A", "pilot", [episode], interrupt=(mode == "interrupt"))
    write_json(target / "COMMITTED.json", {**result, "writer_pid": os.getpid()})


def attempt_hashes(path):
    return {r.relative_to(path).as_posix(): digest(r) for r in path.rglob("*") if r.is_file()}


def run_recovery(root, physics, ml_python):
    import shutil
    from sim.g3_record import revision, verify_physics, writer_lock

    source = Path(__file__).resolve().parents[1]
    worktree = physics.resolve()
    root = root.resolve()
    require(worktree != source and source not in worktree.parents and revision(worktree) == revision(source),
            "TEST_ONLY physical recovery needs a same-revision isolated worktree")
    fixture = root / f"TEST_ONLY_recovery_{time.time_ns()}"
    fixture.mkdir()
    logs = fixture / "logs"
    allocated = load_placements(root, "pilot-first")[0]
    for name in ("placements", "config", "split-summary", "test-reservation", "plan-hashes"):
        shutil.copy2(root / (name + ".json"), fixture)
    verify_physics(fixture, worktree, source, bind=True)
    commands = []
    outcomes = []
    for key, code in (*KILL.items(), ("physical-fail", 0)):
        case = fixture / f"TEST_ONLY_{key}"
        case.mkdir()
        write_json(case / "assignment.json", allocated)
        cli = [sys.executable, "-u", "-m", "tools.check_g3", "recovery",
               "--root", str(case), "--recovery-child"]
        commands.append(subprocess_probe(logs, key, cli + [key], worktree, code))
        first, = attempts_for(case, allocated)
        before = attempt_hashes(first)
        existing = committed_for(case, allocated)
        expected_status = {"during-record": "INCOMPLETE", "before-marker": "INCOMPLETE",
                           "after-marker": "DONE", "physical-fail": "FAIL"}[key]
        require(attempt_status(first) == expected_status, f"Wrong preserved status: {key}")
        with writer_lock(case):
            commands.append(subprocess_probe(logs, key + "-concurrent-writer",
                                             cli + ["lock"], worktree, 1))
            require("A dataset writer owns this output root" in
                    (logs / (key + "-concurrent-writer") / "stderr.log").read_text(encoding="utf-8"),
                    "Concurrent writer must fail on the OS lock")
        commands.append(subprocess_probe(logs, key + "-resume", cli + ["resume"], worktree, 0))
        representative = committed_for(case, allocated)
        require(representative is not None and before == attempt_hashes(first),
                f"Interrupted original changed or never recovered: {key}")
        tries = attempts_for(case, allocated)
        if existing is None:
            require(len(tries) == 2 and representative != first
                    and attempt_status(representative) == "DONE", f"Invalid recovery retry: {key}")
            meta_first, meta_second = [read_json(path / "result.json") for path in tries]
            require(meta_first["placement_record"] == meta_second["placement_record"]
                    and meta_first["episode"] != meta_second["episode"],
                    f"Recovered placement or actual episode identity is incorrect: {key}")
        else:
            require(existing == representative == first and len(tries) == 1,
                    f"Completed record was retried: {key}")
        outcomes.append({"scenario": key, "first_status": expected_status,
                         "attempt_paths": [path.relative_to(fixture).as_posix() for path in tries],
                         "representative": representative.relative_to(fixture).as_posix(),
                         "first_hashes": before})
    initial = fixture / "interrupted-export"
    rebuilt = fixture / "rebuilt-export"
    command = [str(ml_python.resolve()), "-u", "-m", "tools.check_g3", "recovery",
               "--root", str(root), "--export-target"]
    commands.append(subprocess_probe(logs, "export-interrupt",
                                     command + [str(initial), "--export-child", "interrupt"], source, 94))
    require(not (initial / "COMMITTED.json").exists(), "Interrupted export had a commit marker")
    before = attempt_hashes(initial)
    commands.append(subprocess_probe(logs, "export-rebuild",
                                     command + [str(rebuilt), "--export-child", "rebuild"], source, 0))
    commands.append(subprocess_probe(logs, "export-reload",
                                     command + [str(rebuilt), "--export-child", "verify"], source, 0))
    require(before == attempt_hashes(initial) and bool(before), "Interrupted export was changed")
    links = ledger(rebuilt / "A" / "pilot", "links")
    production = ledger(root / "exports" / "pilot" / "A" / "pilot", "links")
    require(links == production[:len(links)], "Rebuilt links differ on the same source attempt")
    summary = {"TEST_ONLY": True, "commands": commands, "episode_cases": outcomes,
               "interrupted_export_hashes": before, "rebuilt_export_hashes": attempt_hashes(rebuilt),
               "rebuilt_rows": len(links), "free_bytes_after": shutil.disk_usage(root).free}
    write_json(fixture / "result.json", summary)
    print(json.dumps({"recovery": str(fixture / "result.json"), "rebuilt_rows": len(links)}), flush=True)


def sync_recording(root):
    """TEST_ONLY two real staging checkpoints for parent-death integration tests."""
    pending = [75, 150]

    def pause(point, attempt):
        if point != "during-record" or not pending or attempt.env.tick < pending[0]:
            return
        tick = pending.pop(0)
        write_json(root / f"ready-{tick}.json",
                   {"pid": os.getpid(), "parent": os.getppid(), "tick": attempt.env.tick,
                    "attempt": attempt.meta["attempt"], "episode": attempt.meta["episode"],
                    "time": time.time(), "ledger_seq": attempt.ledger_seq})
        deadline = time.monotonic() + 120
        while not (root / f"release-{tick}").exists():
            require(time.monotonic() < deadline, "TEST_ONLY synchronization timeout")
            time.sleep(.05)

    return pause
