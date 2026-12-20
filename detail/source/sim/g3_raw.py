"""Inspect and validate raw G3 attempts without importing MuJoCo."""
from collections import Counter
from io import BytesIO
import hashlib
import json
import math
from zipfile import ZipFile

import numpy as np
from PIL import Image

from sim.g3_split import digest, read_json, validate_placement


CAMERAS = ("work", "inspect")
PHYSICAL_STATUSES = {"DONE", "FAIL"}


def ledger(attempt, name):
    path = attempt / f"{name}.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def marker(attempt, verify=True):
    path = attempt / "COMMITTED.json"
    if not path.is_file():
        return None
    data = read_json(path)
    if verify:
        require(attempt.parent.parent.name == "raw" and all(p.is_file() for p in attempt.iterdir()),
                f"{attempt}: staging marker or nested files")
        require(data["assignment"] == attempt.parent.name and data["attempt_id"] == attempt.name
                and type(data["version"]) is int and data["version"] == 1, f"{attempt}: marker identity")
        files = {p.name: digest(p) for p in sorted(attempt.iterdir())
                 if p.is_file() and p.name != path.name}
        require(data["files"] == files, f"{attempt}: committed file list or hashes changed")
        require(data["summary"]["status"] in PHYSICAL_STATUSES, f"{attempt}: unexpected committed status")
    return data


def attempt_status(attempt):
    meta_path = attempt / "result.json"
    meta = read_json(meta_path) if meta_path.exists() else {}
    committed = marker(attempt, verify=False)
    if committed:
        return committed["summary"]["status"]
    return "INTERRUPTED" if meta.get("status") == "INTERRUPTED" else "INCOMPLETE"


def attempts_for(root, row):
    bases = (root / kind / row["id"] for kind in ("raw", "staging"))
    attempts = [path for base in bases if base.is_dir() for path in base.iterdir() if path.is_dir()]
    # Attempt names contain creation time and unique suffix, including pending attempts.
    return sorted(attempts, key=lambda path: path.name)


def committed_for(root, row, verify=True):
    representatives = [path for path in attempts_for(root, row) if marker(path, verify=verify)]
    require(len(representatives) <= 1, f"{row['id']}: duplicate completed attempt")
    return representatives[0] if representatives else None


def open_image(archive, name):
    with Image.open(BytesIO(archive.read(name))) as image:
        require(image.format == "PNG" and image.mode == "RGB", f"{name}: expected RGB PNG")
        result = np.array(image)
    require(result.shape == (256, 256, 3) and result.dtype == np.uint8, f"{name}: invalid RGB")
    return result


def check_clock(meta, observations, actions, transitions, controls, evaluations):
    episode = meta["episode"]
    observed_by_id = {row["frame_id"]: row for row in observations}
    require(len(observed_by_id) == len(observations), "Duplicate frame ID")
    for index, row in enumerate(observations):
        step = row["step"]
        require(type(step) is int, f"{episode}: non-integer observation step {step}")
        state = np.array(row["q"] + row["velocity"] + [row["gap"]])
        require(step == 25 * index and abs(row["sim_time"] - step * .002) <= 1e-8
                and row["frame_id"] == f"{episode}_{step:05d}"
                and state.shape == (13,) and np.isfinite(state).all()
                and row["source"] == "LIVE" and row["policy_mode"] == "EXPERT",
                f"Invalid observation at {step}")
    incomplete = bool(transitions and transitions[-1].get("incomplete"))
    ready = len(actions) - int(incomplete)
    terminal = meta["status"] == "DONE"
    require(len(actions) == len(transitions) == len(controls)
            and ready == len(evaluations)
            and (len(observations) in (len(actions), len(actions) + 1))
            and (not terminal or (not incomplete and len(observations) == len(actions) + 1)),
            "Wrong action/transition/evaluation/terminal counts")
    for index, (action, transition, ctrl) in enumerate(zip(actions, transitions, controls, strict=True)):
        start = index * 25
        aid = f"{episode}_{index}"
        frame = observed_by_id.get(action["frame_id"])
        require(frame is not None and frame["step"] == start
                and action["step"] == start and action["phase"] == frame["phase"]
                and action["next_step"] == start + 25
                and action["action_id"] == transition["action_id"] == ctrl["action_id"] == aid
                and ctrl["start_step"] == start,
                f"Invalid transition key {aid}")
        values = np.array(action["action"])
        actual = np.array(ctrl["controls"], dtype=np.float64).reshape(-1, 7)
        applied = transition["applied_steps"]
        require(values.shape == (7,) and np.isfinite(values).all() and 0 <= values[-1] <= 1
                and np.isfinite(actual).all() and len(actual) == applied
                and transition["step"] == ctrl["step"] == start + applied,
                f"Invalid applied controls {aid}")
        first_ctrl = np.array(action["ctrl_before"], dtype=np.float64)
        if index:
            np.testing.assert_allclose(first_ctrl, controls[index - 1]["controls"][-1], atol=1e-12, rtol=0)
        if applied:
            before = np.vstack((first_ctrl, actual[:-1]))
            expected = before[:, :6] + np.clip(values[:6] - before[:, :6], -.002, .002)
            np.testing.assert_allclose(actual[:, :6], expected, atol=1e-12, rtol=0)
            np.testing.assert_allclose(actual[:, 6], 255 * values[6], atol=1e-12, rtol=0)
        if transition.get("incomplete"):
            require(index == len(actions) - 1 and not terminal and 0 <= applied <= 25
                    and transition["next_frame_id"] is None, f"Invalid partial transition {aid}")
            continue
        next_frame = transition["next_frame_id"]
        require(applied == 25 and next_frame == f"{episode}_{start + 25:05d}",
                f"Invalid completed transition {aid}")
        if terminal or index < len(actions) - 1:
            require(next_frame in observed_by_id, f"Missing next observation {aid}")
        np.testing.assert_allclose(actual[-1], evaluations[index]["ctrl_after"], atol=1e-12, rtol=0)
    if terminal:
        require(observations[-1]["step"] == meta["ticks"], "Wrong terminal step")
    return observed_by_id


def check_observation_files(meta, observations):
    episode = meta["episode"]
    require(len(episode) == 32 and all(c in "0123456789abcdef" for c in episode),
            f"Invalid episode {episode}")
    for index, row in enumerate(observations):
        step = row["step"]
        for role in CAMERAS:
            expected = f"{episode}_{index * 25:05d}_{role}.png"
            require(row.get(role) == expected,
                    f"raw frame {role} at {step}: expected={expected} measured={row.get(role)}")


def check_events(path, meta, events, captures):
    previous = -1
    faces = []
    for i, event in enumerate(events, 1):
        step, tag = event["step"], event["event"]
        context = f"{path} snapshot {i} at {step}"
        require(type(step) is int and previous <= step <= meta["ticks"]
                and type(event["event_id"]) is int and event["event_id"] == i
                and abs(event["sim_time"] - .002 * step) <= 1e-8
                and all(event[k] == meta[k] for k in ("run_id", "episode", "attempt"))
                and tag.isascii() and tag.replace("_", "").isalnum(), context)
        previous = step
        if "files" not in event:
            require(i == len(events) and tag == "fail" and meta["status"] == "FAIL", context)
            continue
        files = {role: f"{step:05d}_{i:03d}_{tag}_{role}.png"
                 for role in ("overview", "inspect", "work", "clearance")}
        require(event["files"] == files, f"{context} expected={files} actual={event['files']}")
        if tag.startswith("face"):
            faces.append((tag, step, event["phase"]))
    require(faces == [(f"face{i}", c["step"], f"capture{i}") for i, c in enumerate(captures, 1)],
            f"{path}: face snapshots {faces} disagree with captures")
    for i, c in enumerate(captures, 1):
        require(type(c["face"]) is int and type(c["step"]) is int and
                c["capture_id"] == f"{meta['episode']}_{c['step']:05d}_face{i}",
                f"{path}: capture {i} at {c['step']}")


def inspect_attempt(attempt, placement, *, verify_pixels=True):
    meta = read_json(attempt / "result.json")
    require(meta["status"] in PHYSICAL_STATUSES and json.dumps(meta["placement_record"], sort_keys=True) == json.dumps(placement, sort_keys=True),
            f"{attempt}: invalid outcome or placement")
    x, y, yaw = validate_placement(placement)
    angle = math.radians(yaw) / 2
    expected_pose = [x, y, .019, math.cos(angle), 0, 0, math.sin(angle)]
    np.testing.assert_allclose(meta["initial_part_pose"], expected_pose, rtol=0, atol=1e-12)
    require(meta["seed"] == placement["seed"] and meta["variant"] == placement["variant"],
            "Placement seed/variant mismatch")
    observations, actions, transitions, controls, evaluations = [
        ledger(attempt, name) for name in ("observations", "actions", "transitions", "physics_ctrl", "eval")]
    try:
        check_observation_files(meta, observations)
        observed_by_id = check_clock(meta, observations, actions, transitions, controls, evaluations)
    except ValueError as exc:
        raise ValueError(f"{attempt}: {exc}") from exc
    captures, handoffs, commands, optics, events = [
        ledger(attempt, name) for name in ("captures", "handoff", "command", "optics", "events")]
    require([event["event_id"] for event in events] == list(range(1, len(events) + 1)),
            "Invalid event IDs")
    for index, capture in enumerate(captures):
        frame = observed_by_id.get(capture["frame_id"])
        require(frame is not None and capture["step"] == frame["step"] and capture["face"] == index + 1
                and optics[index]["capture_id"] == capture["capture_id"]
                and capture["ledger_seq"] < optics[index]["ledger_seq"],
                "Capture, observation or optics linkage mismatch")
    require(len(handoffs) <= 1 and len(commands) <= 1 and len(captures) <= 2, "Duplicated decision event")
    require(meta["attempt"] == attempt.name and meta["case"] == placement["id"] == attempt.parent.name
            and type(meta["goal"]) is int and meta["goal"] == placement["goal"], f"{attempt}: identity mismatch")
    if commands:
        command, = commands
        handoff, = handoffs
        require(len(captures) == 2 and captures[1]["ledger_seq"] < handoff["ledger_seq"] < command["ledger_seq"]
                and command["step"] == handoff["step"] == captures[1]["step"]
                and command["goal"] == placement["goal"] and command["goal_source"] == "G3_PLANNED",
                "Command published out of order or has wrong source")
    cut = commands[0]["step"] if commands else None
    for item in observations + actions:
        require(type(item["step"]) is int and (item["phase"] == "sort") ==
                (cut is not None and item["step"] >= cut) and "goal" not in item,
                f"{attempt}: command boundary phase")
    sort_phases = [x for x in ledger(attempt, "phases") if x["phase"] == "sort"]
    if meta["status"] == "DONE":
        require(cut is not None and len(sort_phases) == 1 and sort_phases[0]["step"] == cut
                and commands[0]["ledger_seq"] < sort_phases[0]["ledger_seq"] < observations[cut // 25]["ledger_seq"],
                f"{attempt}: Sort phase order")
    if commands:
        validate_handoff(attempt, cut, captures, optics, handoff, command, observations, actions,
                         transitions, evaluations, meta["status"])
    check_events(attempt, meta, events, captures)
    committed = marker(attempt, verify=False)
    if committed:
        size = sum(p.stat().st_size for p in attempt.iterdir() if p.name != "COMMITTED.json")
        require(size == committed["summary"]["raw_bytes"], f"{attempt}: raw_bytes mismatch measured={size}")
    from sim.g3_placement import reconstruct
    placed = reconstruct(attempt, meta, placement, events, controls, evaluations, observations)
    named = {row[camera] for row in observations for camera in CAMERAS}
    event_names = {name for event in events for name in event.get("files", {}).values()}
    require(not (named & event_names), "Event and observation filenames collide")
    capture_rgb_differences = {}
    if named or event_names or (attempt / "frames.zip").exists():
        with ZipFile(attempt / "frames.zip") as archive:
            require(len(archive.namelist()) == len(named | event_names)
                    and set(archive.namelist()) == named | event_names,
                    "PNG archive contents differ from frame log")
            png_hashes = read_json(attempt / "frame-hashes.json")
            require(set(png_hashes) == named | event_names, "PNG hash index differs from frame log")
            for name in png_hashes:
                require(hashlib.sha256(archive.read(name)).hexdigest() == png_hashes[name],
                        f"PNG checksum mismatch: {name}")
                if verify_pixels:
                    open_image(archive, name)
            if verify_pixels:
                for capture in captures:
                    snapshot, = [event for event in events if event["step"] == capture["step"]
                                 and event["event"] == f"face{capture['face']}"]
                    frame = observed_by_id[capture["frame_id"]]
                    capture_rgb_differences[capture["capture_id"]] = {
                        camera: int(np.abs(open_image(archive, frame[camera]).astype(np.int16)
                                           - open_image(archive, snapshot["files"][camera])).max())
                        for camera in CAMERAS}
    decisions = len(commands)
    counts = Counter(row["phase"] for row in actions)
    valid = (placed and len(captures) == 2 and decisions == 1
             and len(optics) == 2 and all(row["valid"] for row in optics)
             and "placement" in meta["metrics"])
    if meta["status"] == "DONE":
        require(valid, "DONE lacked valid two-face capture or physical placement")
    result = {
        "episode": meta["episode"], "status": meta["status"], "failure": meta.get("error"),
        "elapsed_s": meta["elapsed"], "observations": len(observations), "actions": len(actions),
        "phase_counts": dict(counts), "capture_count": len(captures), "decision_count": decisions,
        "capture_rgb_max_abs_difference": capture_rgb_differences,
        "command_step": cut, "eligible": valid, "terminal_step": meta.get("ticks"),
        "same_target_actions": sum(not any(row["delta"]) for row in actions[1:]),
        "same_observed_pose": sum(bool(np.linalg.norm(np.subtract(left["q"], right["q"])) <= 1e-6)
                                  for left, right in zip(observations, observations[1:])),
        "raw_bytes": sum(path.stat().st_size for path in attempt.iterdir() if path.is_file()),
    }

    committed = marker(attempt, verify=False)
    if committed is not None:
        result["raw_bytes"] -= (attempt / "COMMITTED.json").stat().st_size
        for key, value in result.items():
            if not verify_pixels and key == "capture_rgb_max_abs_difference":
                continue
            recorded = committed["summary"][key]
            require(json.dumps(value, sort_keys=True) == json.dumps(recorded, sort_keys=True),
                    f"{attempt}: {key} mismatch measured={value} recorded={recorded}")
    return result


def handoff_gap(q):
    # Forward kinematics in the gripper's local yz plane, hand/2f85.xml.
    # Each spring link rotates about its base, the follower about (-.018,.0065).
    import cmath

    def pad(i):
        return .0132 + cmath.exp(1j * q[i]) * (
            .037 + .044j + cmath.exp(1j * q[i+1]) * (-.0035 + .035145j))

    return abs(pad(8) + pad(12).conjugate()) - .008


def validate_handoff(path, cut, captures, optics, hand, cmd, obs, acts, transitions, evaluations, status):
    reason = f"{path}: capture/handoff/Sort order or measurement at {cut}"
    require(type(cut) is int and cut > 0 and cut % 25 == 0 and type(cmd["goal"]) is int
            and cmd["phase"] == "sort" and hand["phase"] == "capture2"
            and captures[0]["step"] < cut and len(optics) == 2, reason)
    for face, (cap, lens) in enumerate(zip(captures, optics, strict=True), 1):
        require(cap["capture_id"] == f"{cap['frame_id']}_face{face}"
                and cap["phase"] == lens["phase"] == f"capture{face}"
                and lens["face"] == face and lens["step"] == cap["step"], reason)
    i = cut // 25
    chain = [captures[0], optics[0], acts[i-1], transitions[i-1], evaluations[i-1],
             captures[1], optics[1], hand, cmd]
    require(acts[i-1]["phase"] == transitions[i-1]["phase"] == "capture2"
            and transitions[i-1]["next_frame_id"] == captures[1]["frame_id"]
            and evaluations[i-1]["ctrl_after"] == hand["ctrl"]
            and evaluations[i-1]["part"] == hand["part"] and evaluations[i-1]["pad"] == hand["pad"], reason)
    if i < len(obs):
        frame = obs[i]
        chain.append(frame)
        require(hand["qpos"][:6] == frame["q"] and hand["qvel"][:6] == frame["velocity"]
                and hand["time"] == frame["sim_time"] and abs(handoff_gap(hand["qpos"]) - frame["gap"]) < 1e-10
                and frame["frame_id"] == captures[1]["frame_id"], reason)
    if i < len(acts):
        chain.append(acts[i])
        require(acts[i]["ctrl_before"] == hand["ctrl"], reason)
    else:
        require(status == "FAIL", reason)
    require(all(type(row["ledger_seq"]) is int and type(row["step"]) is int for row in chain)
            and all(x["ledger_seq"] < y["ledger_seq"] for x, y in zip(chain, chain[1:])), reason)
