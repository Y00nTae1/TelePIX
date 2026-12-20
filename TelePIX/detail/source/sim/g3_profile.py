"""Summarize observed G3 collection coverage and data losses by approved block."""
from collections import Counter, defaultdict
from zipfile import ZipFile

import numpy as np

from sim.g3_raw import inspect_attempt, attempt_status, attempts_for, committed_for, ledger, open_image, require
from sim.g3_split import COLLECT_BLOCKS, digest, distribution, load_placements, read_json, write_json


def summarize_array(values):
    result = np.asarray(values, dtype=np.float64)
    if not result.size:
        return {"count": 0}
    return {"count": len(result), "mean": result.mean(axis=0).tolist(),
            "std": result.std(axis=0).tolist(), "min": result.min(axis=0).tolist(),
            "max": result.max(axis=0).tolist()}


def contact_summary(attempt):
    path = attempt / "contact.jsonl"
    if not path.is_file():
        return {"reported": 0}
    import json

    measured = 0
    bilateral = 0
    maximum_slip = 0.
    maximum_turn = 0.
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            measured += 1
            bilateral += int(min(row.get("support", [0, 0])) > 0)
            maximum_slip = max(maximum_slip, row.get("slip", 0.))
            maximum_turn = max(maximum_turn, row.get("turn", 0.))
    return {"reported": measured, "bilateral": bilateral,
            "maximum_slip": maximum_slip, "maximum_turn": maximum_turn}


def photo_signature(attempt, observation):
    with ZipFile(attempt / "frames.zip") as archive:
        return np.r_[open_image(archive, observation["work"])[::32, ::32].reshape(-1),
                     open_image(archive, observation["inspect"])[::32, ::32].reshape(-1)].astype(np.int16)


def nearest_signatures(signatures):
    results = []
    if not signatures:
        return results
    for left, right in (("pilot", "train"), ("pilot", "val"), ("train", "val")):
        lrows, rrows = signatures[left], signatures[right]
        if not lrows or not rrows:
            continue
        distances = np.zeros((len(lrows), len(rrows)), dtype=np.float64)
        for i, (_, signature) in enumerate(lrows):
            for j, (_, other) in enumerate(rrows):
                distances[i, j] = np.abs(signature - other).mean()
        i, j = np.unravel_index(distances.argmin(), distances.shape)
        results.append({"split": [left, right], "closest_assignments": [lrows[i][0], rrows[j][0]],
                        "min_mean_abs_sampled_channel": float(distances[i, j]),
                        "identical_sampled_signature_pairs": int((distances == 0).sum()),
                        "compared_pairs": int(distances.size), "sampling_stride_pixels": 32})
    return results


def phase_profile(observations, actions, evaluations):
    by_step = {row["step"]: row for row in observations}
    applied = {row["step"]: row for row in evaluations}
    phases = defaultdict(list)
    for action in actions:
        observed = by_step[action["step"]]
        completed = applied.get(action["next_step"])
        command = action["action"]
        target_difference = float(np.linalg.norm(np.subtract(command[:6], observed["q"])))
        next_obs = by_step.get(action["next_step"])
        actual_motion = float(np.linalg.norm(np.subtract(next_obs["q"], observed["q"]))) if next_obs else None
        phases[action["phase"]].append((observed, action, completed, actual_motion, target_difference))
    return phases


def profile(root, block, out, earlier=None, *, contacts=False):
    if block == "all-development":
        rows = [row for name in COLLECT_BLOCKS for row in load_placements(root, name)]
    else:
        rows = load_placements(root, block)
    counts = Counter()
    qualified = []
    failures = Counter()
    stage = Counter()
    c_states = defaultdict(list)
    phase = defaultdict(list)
    signatures = defaultdict(list)
    outcomes = []
    prior_attempts = []
    if earlier is not None:
        require(digest(earlier / "plan-hashes.json") == digest(root / "plan-hashes.json"),
                "Earlier incomplete run differs in assigned population")
    for row in rows:
        for attempt in attempts_for(root, row):
            counts[f"attempt_{attempt_status(attempt)}"] += 1
        if earlier is not None:
            for attempt in attempts_for(earlier, row):
                meta_path = attempt / "result.json"
                status = attempt_status(attempt)
                require(status in ("INCOMPLETE", "INTERRUPTED"), "Earlier run has a completed attempt")
                prior_attempts.append({"assignment": row["id"], "group": row["group"], "seed": row["seed"],
                                       "attempt": str(attempt), "commit_status": status,
                                       "physical_status": read_json(meta_path).get("status")
                                       if meta_path.exists() else "NOT_RECORDED"})
                counts[f"attempt_{status}"] += 1
        attempt = committed_for(root, row)
        if not attempt:
            counts["uncommitted_assignments"] += 1
            continue
        result = inspect_attempt(attempt, row, verify_pixels=False)
        counts[f"assignment_{result['status']}"] += 1
        meta = read_json(attempt / "result.json")
        metrics = meta["metrics"]
        observations = ledger(attempt, "observations")
        actions = ledger(attempt, "actions")
        evaluations = ledger(attempt, "eval")
        for name, measurements in phase_profile(observations, actions, evaluations).items():
            phase[name].extend(measurements)
        defects = {0: None, 1: 1, 2: 2}
        if "grip" in metrics:
            stage["grip_reached"] += 1
            stage["grip_valid"] += int(min(metrics["grip"]["force"]) > 0)
        if "lift" in metrics:
            stage["lift_valid"] += int(metrics["lift_ticks"] >= 250)
        for face in (1, 2):
            if capture := metrics.get(f"capture{face}"):
                stage[f"capture{face}_reached"] += 1
                stage[f"capture{face}_valid"] += int(capture["valid"])
        stage["command_reached"] += result["decision_count"]
        if placement := metrics.get("placement"):
            stage["placement_reached"] += 1
            stage["placement_valid"] += int(placement["valid"] and placement["stable_ticks"] >= 250)
        if result["eligible"]:
            qualified.append(row)
        else:
            failures[result["failure"] or "eligibility"] += 1
        command_step = result["command_step"]
        if command_step is not None:
            handoff, = ledger(attempt, "handoff")
            c_states[row["goal"]].append(handoff["qpos"][:6] + handoff["part"])
        if observations:
            signatures[row["split"]].append((row["id"], photo_signature(attempt, observations[0])))
        outcomes.append({"assignment": row["id"], "attempt": attempt.relative_to(root).as_posix(),
                         "status": result["status"], "eligible": result["eligible"],
                         "defect_face_evaluation_only": defects[row["variant"]],
                         "goal": row["goal"], "label_destination_mismatch": int(row["variant"] != 0) != row["goal"],
                         "contacts": contact_summary(attempt) if contacts else None,
                         "command_step": command_step, "raw_bytes": result["raw_bytes"],
                         "elapsed_s": result["elapsed_s"]})
    for row in prior_attempts:
        current = next((item for item in outcomes if item["assignment"] == row["assignment"]), None)
        if current:
            row["corresponding_current_attempt"] = current["attempt"]
    profiles = {}
    for name, measured in phase.items():
        observe, action, applied, motion, error = zip(*measured)
        profiles[name] = {
            "steps": len(measured),
            "state_q_rad": summarize_array([row["q"] for row in observe]),
            "state_gap_m": summarize_array([row["gap"] for row in observe]),
            "targets_rad_and_closure": summarize_array([row["action"] for row in action]),
            "target_delta": summarize_array([row["delta"] for row in action]),
            "target_vs_measured_q_norm_rad": summarize_array(error),
            "ctrl_after": summarize_array([row["ctrl_after"] for row in applied if row is not None]),
            "observed_motion_norm_rad": summarize_array([value for value in motion if value is not None]),
            "target_hold_count": sum(not any(row["delta"]) for row in action if row["step"] > 0),
            "measured_hold_count": sum(value is not None and value <= 1e-6 for value in motion),
            "closure_change_count": sum(abs(row["delta"][6]) > 0 for row in action if row["step"] > 0),
        }
    report = {"block": block, "planned_assignments": len(rows), "counts": dict(counts),
              "stage_counts": dict(stage), "failures": dict(failures),
              "raw_bytes": sum(row["raw_bytes"] for row in outcomes),
              "physical_seconds": sum(row["elapsed_s"] for row in outcomes),
              "coverage": {"planned": distribution(rows), "eligible": distribution(qualified)},
              "goal_conditioned_handoff": {str(key): summarize_array(c_states[key]) for key in (0, 1)},
              "phase_profile": profiles, "sampled_image_similarity": nearest_signatures(signatures),
              "outcomes": outcomes, "earlier_attempts": prior_attempts}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, report)
    return out
