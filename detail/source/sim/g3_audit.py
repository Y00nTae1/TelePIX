"""Audit local LeRobot data against the original G3 physical attempts."""
from collections import Counter, defaultdict
from decimal import Decimal, localcontext
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
from zipfile import ZipFile

import numpy as np

from sim.g3_dataset import (ActDataset, BATCH_KEYS, CHUNK, FEATURE_KEYS, FPS, IMAGE_KEYS,
                            b_sample, chunk_targets, learned_scopes, load_policy)
from sim.g3_raw import CAMERAS, inspect_attempt, ledger, marker, attempts_for, open_image, require
from sim.g3_split import load_placements, digest, read_json, write_json


def audit_frames(path, spec, meta):
    episode = meta["episode"]
    require(meta["case"] == spec["id"] == path.parent.name and meta["attempt"] == path.name
            and len(episode) == 32 and all(c in "0123456789abcdef" for c in episode),
            f"{path}: independent episode identity")
    expected = set()
    for i, row in enumerate(ledger(path, "observations")):
        tick = 25 * i
        fid = "%s_%05d" % (episode, tick)
        require(type(row["step"]) is int and row["step"] == tick and row["frame_id"] == fid
                and abs(row["sim_time"] - tick / 500) <= 1e-8, f"{path}: independent clock {fid}")
        for camera in ("inspect", "work"):
            key = fid + "_" + camera + ".png"
            require(row.get(camera) == key,
                    f"{path}: independent frame {camera} at {tick} expected={key} actual={row.get(camera)}")
            expected.add(key)
    captures = ledger(path, "captures")
    faces = 0
    for i, event in enumerate(ledger(path, "events"), 1):
        tag, tick = event["event"], event["step"]
        require(event["event_id"] == i and type(tick) is int and event["episode"] == episode
                and event["attempt"] == path.name and event["run_id"] == meta["run_id"]
                and abs(event["sim_time"] - tick / 500) <= 1e-8, f"{path}: audit event {i}")
        if "files" not in event:
            require(tag == "fail" and meta["status"] == "FAIL", f"{path}: missing snapshot {tag}")
            continue
        roles = ("work", "clearance", "overview", "inspect")
        require(set(event["files"]) == set(roles), f"{path}: audit roles {tag}")
        for role in roles:
            key = "%05d_%03d_%s_%s.png" % (tick, i, tag, role)
            require(event["files"][role] == key and key not in expected,
                    f"{path}: audit snapshot expected={key} actual={event['files'][role]}")
            expected.add(key)
        if tag.startswith("face"):
            faces += 1
            fid = "%s_%05d" % (episode, tick)
            require(faces <= len(captures), f"{path}: unexpected {tag}")
            cap = captures[faces-1]
            require(tag == "face%d" % faces and cap["face"] == faces and cap["step"] == tick
                    and cap["frame_id"] == fid and cap["capture_id"] == fid + "_" + tag
                    and fid + "_inspect.png" in expected, f"{path}: independent capture {tag} at {tick}")
    require(len(captures) == faces, f"{path}: missing face snapshot")
    return expected


def audit_archive(path, expected):
    hashes = read_json(path / "frame-hashes.json")
    with ZipFile(path / "frames.zip") as archive:
        require(set(hashes) == expected == set(archive.namelist()) and len(archive.infolist()) == len(expected),
                f"{path}: independent ZIP inventory")
        for key in hashes:
            require(hashlib.sha256(archive.read(key)).hexdigest() == hashes[key], f"{path}: independent PNG checksum mismatch {key}")
            open_image(archive, key)


def audit_settling(path, spec, cut):
    """Independent support, rotated extents, gap and consecutive-tick calculation."""
    from sim.g3_placement import binding, compare, contacts

    meta = read_json(path / "result.json")
    target, goal_floor, part = binding(meta, spec)
    stages = {"sort": 0, "before_release": 1, "after_release": 2, "done": 3}
    stamps = []
    for event in ledger(path, "events"):
        if event["event"] in stages:
            require(stages[event["event"]] == len(stamps) and event["phase"] == "sort"
                    and (not stamps or event["step"] > stamps[-1]), f"{path}: independent release sequence")
            stamps.append(event["step"])
    complete = meta["status"] == "DONE"
    if complete:
        require(len(stamps) == 4 and stamps[0] == cut and stamps[3] == meta["ticks"],
                f"{path}: independent release clock")
    rows = [ledger(path, k) for k in ("physics_ctrl", "eval", "observations")]
    invalid_at = 0
    metrics = None
    stable = 0
    for c in contacts(path, meta, *rows):
        t = c["step"]
        if len(stamps) < 2 or t <= stamps[1]:
            if type(c["placed_ticks"]) is not int or c["placed_ticks"] != 0:
                raise ValueError(f"{path}: independent placed_ticks at {t} expected 0 got {c['placed_ticks']}")
            invalid_at = t
            continue
        loc = f"{path} independent {t}"
        q = c["qpos"]
        w, x, y, z = q[17:]
        center = q[14:17]
        # Projection of a rotated cuboid on each world axis.
        rows_r = ((w*w+x*x-y*y-z*z, 2*x*y-2*z*w, 2*x*z+2*y*w),
                  (2*x*y+2*z*w, w*w-x*x+y*y-z*z, 2*y*z-2*x*w),
                  (2*x*z-2*y*w, 2*y*z+2*x*w, w*w-x*x-y*y+z*z))
        dx, dy, dz = (.04*abs(a)+.02*abs(b)+.018*abs(d) for a, b, d in rows_r)
        xy = max(abs(center[0]-target[0])+dx, abs(center[1]-target[1])+dy)
        lo, hi = center[2]-dz, center[2]+dz

        def finger(i):
            u, v = q[i], q[i]+q[i+1]
            return (.0132+.037*math.cos(u)-.044*math.sin(u)-.0035*math.cos(v)-.035145*math.sin(v),
                    .037*math.sin(u)+.044*math.cos(u)-.0035*math.sin(v)+.035145*math.cos(v))

        r, l = finger(8), finger(12)
        gap = math.hypot(r[0]+l[0], r[1]-l[1])-.008
        loads = [0., 0.]
        touches = False
        for pair in c["forces"]:
            for idx in (0, 1):
                if pair[idx] in part:
                    other = pair[1-idx]
                    touches |= other == goal_floor
                    if other in (63, 64, 51, 52):
                        loads[int(other < 60)] += pair[3]
        compare(loc, "floor", c["floor"], touches)
        compare(loc, "support", c["support"], loads)
        compare(loc, "gap", c["gap"], gap)
        linear, angular = (math.sqrt(sum(x*x for x in v)) for v in (c["qvel"][14:17], c["qvel"][17:]))
        good = (touches and xy < .1 and .009 <= lo and hi < .09 and gap > .045
                and all(f <= 0 for f in loads) and linear < .01 and angular < .1)
        if not good:
            invalid_at = t
        stable = t-invalid_at
        compare(loc, "placed_ticks", c["placed_ticks"], stable)
        metrics = dict(center=center, linear=linear, angular=angular, floor=touches, max_xy=xy,
                       bottom=lo, top=hi, opening=gap, valid=good, stable_ticks=stable)
    if complete or "placement" in meta["metrics"]:
        require(metrics is not None, f"{path}: independent placement absent")
        for k, value in metrics.items():
            compare(f"{path} independent terminal {meta['ticks']}", k, meta["metrics"]["placement"].get(k), value)
    if complete:
        require(metrics["valid"] and stable >= 250, f"{path}: independent unstable DONE")
    return complete and stable >= 250


def audit_assignments(root, block):
    # Start from allocation, never from the list of episodes that made it to Parquet.
    inventory = {}
    episodes = []
    for spec in load_placements(root, block):
        paths = [p for p in attempts_for(root, spec) if (p / "COMMITTED.json").exists()]
        require(len(paths) == 1, f"{spec['id']}: expected one completed attempt")
        path, = paths
        summary = marker(path, verify=False)["summary"]
        meta = read_json(path / "result.json")
        actions = ledger(path, "actions")
        first = next((x for x in actions if x["phase"] == "sort"), None)
        commands = ledger(path, "command")
        cut = first["step"] if first else None
        if first is None and commands and meta["status"] == "FAIL":
            cut = commands[0]["step"]
        require(type(summary["command_step"]) is type(cut) and summary["command_step"] == cut,
                f"{path}: command_step mismatch measured={cut} recorded={summary['command_step']}")
        eligible = meta["status"] == "DONE"
        if eligible:
            require(len(commands) == 1 and first is not None, f"{path}: missing or duplicate command/Sort")
            cap1, cap2 = ledger(path, "captures")
            hand, = ledger(path, "handoff")
            command, = commands
            sort_frames = [x for x in ledger(path, "observations") if x["phase"] == "sort"]
            chain = [cap2, hand, command, sort_frames[0], first]
            require(cap1["step"] < cut and cap1["ledger_seq"] < cap2["ledger_seq"]
                    and all(x["step"] == cut for x in chain)
                    and all(x["ledger_seq"] < y["ledger_seq"] for x, y in zip(chain, chain[1:]))
                    and command["goal"] == spec["goal"] and "placement" in meta["metrics"]
                    and all(x["valid"] for x in ledger(path, "optics")), f"{path}: independent Sort boundary")
        inventory[path] = audit_frames(path, spec, meta)
        episodes.append((spec, path, dict(summary, eligible=eligible, command_step=cut,
                                           episode=meta["episode"], status=meta["status"])))
    # Also apply physical integrity checks, including the full 25-substep control trace.
    for spec, path, result in episodes:
        record = marker(path)
        size = sum(p.stat().st_size for p in path.iterdir() if p.name != "COMMITTED.json")
        require(size == record["summary"]["raw_bytes"], f"{path}: raw_bytes mismatch measured={size}")
        result["eligible"] = audit_settling(path, spec, result["command_step"])
        require(record["summary"]["eligible"] is result["eligible"], f"{path}: independent eligible mismatch")
        audit_archive(path, inventory[path])
        inspect_attempt(path, spec, verify_pixels=False)
    return episodes


def expected_ids(by_id, module, split=None):
    groups = set()
    ids = []
    for spec, _, result in by_id.values():
        if result["eligible"] and (split is None or spec["split"] == split):
            if module == "C" or spec["group"] not in groups:
                ids.append(spec["id"])
                groups.add(spec["group"])
    return ids


def expected_rows(path, module, spec):
    from itertools import groupby

    actions = ledger(path, "actions")
    observations = ledger(path, "observations")
    selected = [x for x in actions if (x["phase"] == "sort") == (module == "C")]
    for _, group in groupby(selected, key=lambda x: x["phase"]):
        rows = list(group)
        for i, act in enumerate(rows):
            frame = observations[act["step"] // 25]
            state = [*frame["q"], frame["gap"]]
            if module == "C":
                state.extend([1 - spec["goal"], spec["goal"]])
            yield frame, dict(act, remaining=len(rows)-i), np.asarray(state, dtype=np.float32)


def expected_b(root, spec, path, result):
    hashes = read_json(path / "frame-hashes.json")
    slots = [None, None]
    for face, cap in enumerate(ledger(path, "captures"), 1):
        fid = "%s_%05d" % (result["episode"], cap["step"])
        name = fid + "_inspect.png"
        slots[face-1] = dict(capture_id=fid + "_face%d" % face, frame_id=fid,
                             filename=name, sha256=hashes[name])
    return dict(assignment=spec["id"], group=spec["group"], split=spec["split"], block=spec["block"],
                episode=result["episode"], attempt=path.relative_to(root).as_posix(),
                slots=slots, mask=[x is not None for x in slots])


def normalization_scale(std):
    require(math.isfinite(std) and std >= 0, "Invalid population standard deviation")
    return std <= 1e-10, 1.0 if std <= 1e-10 else std


def verify_feature(feature, count, mean, std, context):
    flags, scales = map(list, zip(*(normalization_scale(x) for x in std)))
    prefix = (f"Normalization {context} count={count} std={std} expected constant={flags} "
              f"processor_std={scales} actual={feature!r}")
    require(isinstance(feature, dict) and type(feature.get("count")) is int
            and feature["count"] == count > 0, prefix + " invalid count")
    for name in ("mean", "std", "constant", "processor_std"):
        data = feature.get(name)
        require(type(data) is list and len(data) == len(std), prefix + f" invalid {name} shape")
        for axis, value in enumerate(data):
            valid = (type(value) is bool if name == "constant"
                     else type(value) in (float, int) and abs(value) <= np.finfo(float).max)
            require(valid, prefix + f" axis={axis} invalid {name} type or nonfinite")
    for i, s in enumerate(std):
        label = prefix + f" axis={i}"
        saved, divisor = feature["std"][i], feature["processor_std"][i]
        require(abs(feature["mean"][i] - mean[i]) <= 1e-9, label + " mean mismatch")
        require(saved >= 0 and abs(saved - s) <= 1e-6, label + " std mismatch")
        require(feature["constant"][i] == flags[i] == (saved <= 1e-10), label + " constant mismatch")
        require(divisor > 0 and abs(divisor - scales[i]) <= 1e-6, label + " processor_std mismatch")
        require(divisor == (1.0 if flags[i] else saved), label + " inconsistent divisor")
        if not flags[i]:
            require(abs(divisor / s - 1) <= 1e-6, label + " relative divisor mismatch")
    return dict(count=count, mean=mean, std=std, constant=flags, processor_std=scales,
                max_errors={key: max(abs(x-y) for x, y in zip(feature[key], values, strict=True))
                            for key, values in (("mean", mean), ("std", std), ("processor_std", scales))})


class IndependentStats:
    """Exact integer moments. Every finite float32 is an integer multiple of 2**-149."""

    def __init__(self):
        self.identities = hashlib.sha256()
        self.aggregate = {}

    def add(self, identity, values):
        self.identities.update((identity + "\n").encode())
        for key, value in values.items():
            if key.startswith("observation.images."):
                require(value.dtype == np.uint8 and value.ndim == 3 and value.shape[-1] == 3
                        and 0 < value.size <= 2**32, "Invalid normalization RGB block")
                pixels = value.reshape(-1, 3).astype(np.int64)
                n, scale = len(pixels), 255
                sums = pixels.sum(axis=0).tolist()
                squares = np.einsum("ij,ij->j", pixels, pixels).tolist()
            else:
                require(value.dtype == np.float32 and value.ndim == 1 and value.size
                        and np.isfinite(value).all(), "Invalid normalization vector")
                n, scale = 1, 1 << 149
                ratios = (float(x).as_integer_ratio() for x in value)
                sums = [num * (scale // den) for num, den in ratios]
                squares = [x*x for x in sums]
            count, first, second, _ = self.aggregate.get(key, (0, [0]*len(sums), [0]*len(sums), scale))
            for i, (x, y, _) in enumerate(zip(sums, squares, first, strict=True)):
                first[i] += x
                second[i] += y
            self.aggregate[key] = count + n, first, second, scale

    def check(self, expected, module, split, scope, path):
        identity = self.identities.hexdigest()
        require(identity == expected["inputs_sha256"], "Normalization input identity digest mismatch")
        require(self.aggregate and set(self.aggregate) == set(expected["features"]), "Normalization keys differ")
        for key, (count, first, second, scale) in self.aggregate.items():
            label = f"{module}/{split}/{scope}/{key}"
            width = 3 if key.startswith("observation.images.") else (
                9 if module == "C" and key == "observation.state" else 7)
            require(count > 0 and len(first) == width, "Normalization input shape mismatch " + label)
            mean = [x / (count * scale) for x in first]
            std = []
            with localcontext() as ctx:
                ctx.prec = 80
                for x, y in zip(first, second, strict=True):
                    numerator = count*y - x*x
                    require(numerator >= 0, "Negative normalization variance " + label)
                    std.append(float(Decimal(numerator).sqrt() / (count * scale)))
            proof = verify_feature(expected["features"][key], count, mean, std, label)
            proof.update(module=module, split=split, scope=scope, feature=key, inputs_sha256=identity,
                         stats_sha256=digest(path), algorithm="integer-moments-v1")
            print(json.dumps({"independent_stats": proof}), flush=True)


def verify_export(root, output, block):
    metadata = read_json(output / "COMMITTED.json")
    require(metadata["block"] == block and metadata["plan_sha256"] == digest(root / "plan-hashes.json"),
            "Export belongs to the wrong allocation")
    require(metadata["exported_by_pid"] != os.getpid(), "Reload requires a different process")
    files = {p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob("*"))
             if p.is_file() and p != output / "COMMITTED.json"}
    require(files == metadata["files"], "Export file identity or checksum changed")
    return metadata


def frame_from_reload(value):
    require(tuple(value.shape) == (3, 256, 256) and float(value.min()) >= 0 and float(value.max()) <= 1,
            "LeRobot image range or CHW dimensions differ")
    return value.mul(255).round().byte().permute(1, 2, 0).numpy()


def audit_policy(root, path, module, split, by_id):
    import torch

    started = time.perf_counter()
    links = ledger(path, "links")
    require([rows[0]["assignment"] for _, rows in group_links(links)] == expected_ids(by_id, module, split),
            "Wrong or missing policy assignment sequence")
    dataset = load_policy(path, module, split)
    checked = ActDataset(dataset, links)
    statistics = defaultdict(IndependentStats)
    lengths = Counter()
    excluded = Counter()
    paired = set()
    loader_boundaries = set()
    ambiguity = defaultdict(list)
    n = 0
    for episode_index, rows in group_links(links):
        first = rows[0]
        assignment, attempt, result = by_id[first["assignment"]]
        require(str(root / first["attempt"]) == str(attempt) and assignment["split"] == split,
                "LeRobot linked to wrong physical attempt or split")
        require(result["eligible"], "Ineligible attempt appeared in LeRobot")
        if module == "A":
            require(assignment["group"] not in paired, "Duplicate A placement group")
            paired.add(assignment["group"])
        raw = list(expected_rows(attempt, module, assignment))
        require(len(raw) == len(rows), "Wrong phase-cut row count")
        with ZipFile(attempt / "frames.zip") as archive:
            for local, (link, (observation, action, state)) in enumerate(zip(rows, raw, strict=True)):
                require(link["index"] == n and link["frame_index"] == local and link["episode_index"] == episode_index
                        and link["episode"] == result["episode"] and link["frame_id"] == observation["frame_id"]
                        and link["step"] == action["step"] and link["action_id"] == action["action_id"]
                        and link["phase"] == action["phase"] and link["remaining"] == action["remaining"]
                        and link["assignment"] == assignment["id"] and link["attempt"] == first["attempt"]
                        and link["timestamp"] == local / FPS, "Raw and exported link metadata differ")
                sample = dataset[n]
                require(int(sample["frame_index"]) == local and int(sample["episode_index"]) == episode_index
                        and int(sample["index"]) == n and abs(float(sample["timestamp"]) - local / FPS) <= 1e-6,
                        "LeRobot index or timestamps differ")
                np.testing.assert_allclose(sample["observation.state"].numpy(), state, atol=1e-6, rtol=0)
                np.testing.assert_allclose(sample["action"].numpy(), action["action"], atol=1e-6, rtol=0)
                raw_images = {}
                for camera, key in IMAGE_KEYS.items():
                    filename = "%s_%05d_%s.png" % (result["episode"], action["step"], camera)
                    require(link["image"][camera] == filename, "Image link points to a different physical frame")
                    pixels = open_image(archive, filename)
                    tensor = sample[key]
                    require(tensor.dtype == torch.float32, "LeRobot did not return float32 RGB")
                    np.testing.assert_array_equal(frame_from_reload(tensor), pixels)
                    raw_images[key] = pixels
                applied = min(CHUNK, action["remaining"])
                lengths[str(action["remaining"])] += 1
                excluded[link["phase"]] += CHUNK - applied
                chunk, pad = chunk_targets(checked.actions, n, link["remaining"])
                require(pad.dtype == np.bool_ and not pad[:applied].any() and pad[applied:].all(),
                        "Invalid phase-bounded padding mask")
                raw_targets = [row[1]["action"] for row in raw[local:local + applied]]
                np.testing.assert_allclose(chunk[:applied], raw_targets, rtol=0, atol=1e-6)
                if applied < CHUNK:
                    np.testing.assert_array_equal(chunk[applied:],
                                                  np.repeat(chunk[applied - 1:applied], CHUNK - applied, axis=0))
                boundary = action["phase"], action["remaining"]
                if action["remaining"] in (1, 4, 19, 20, 21) and boundary not in loader_boundaries:
                    training = checked[n]
                    require(frozenset(training) == BATCH_KEYS, "Unexpected LeRobot policy keys")
                    torch.testing.assert_close(training["action"], torch.from_numpy(chunk), atol=0, rtol=0)
                    torch.testing.assert_close(training["action_is_pad"], torch.from_numpy(pad), atol=0, rtol=0)
                    loader_boundaries.add(boundary)
                identity = f"{result['episode']}/{observation['frame_id']}/{action['action_id']}"
                for scope in learned_scopes(assignment):
                    statistics[scope].add(identity, {**raw_images, "observation.state": state,
                                                     "action": np.array(action["action"], np.float32)})
                if split == "pilot" and module == "A":
                    # Small quantized bins set before counting. RGB samples chosen on a fixed 16px grid.
                    key = (np.rint(state / np.array([.001] * 6 + [.0001])).astype(np.int32).tobytes(),
                           *[(image[::16, ::16] // 8).tobytes() for image in raw_images.values()])
                    ambiguity[key].append(action["action"])
                n += 1
    require(n == len(checked) and n > 0, "Unlinked LeRobot rows")
    stored = read_json(path / "g3-stats.json")
    require(set(stored) == set(statistics), "Unexpected or missing normalization scopes")
    for scope, values in statistics.items():
        values.check(stored[scope], module, split, scope, path / "g3-stats.json")
    repeated = [np.array(actions) for actions in ambiguity.values() if len(actions) > 1]
    conflicting = sum(bool((np.ptp(values, axis=0) > 1e-3).any()) for values in repeated)
    pad_counts = {str(length): {"observed": lengths[str(length)], "valid": min(CHUNK, length)}
                  for length in (1, 4, 19, 20, 21)}
    return checked, {"frames": n, "episodes": int(dataset.num_episodes),
                     "elapsed_s": time.perf_counter() - started, "residual_lengths": pad_counts,
                     "padded_slots_by_phase": dict(excluded), "phase_ambiguity_groups": len(repeated),
                     "actual_loader_boundaries": [list(boundary) for boundary in sorted(loader_boundaries)],
                     "phase_ambiguity_conflicting_groups": conflicting,
                     "normalization_scopes_independently_checked": sorted(statistics)}


def group_links(links):
    from itertools import groupby

    for index, (episode_index, rows) in enumerate(groupby(links, key=lambda row: row["episode_index"])):
        require(index == episode_index, "Export episode indices have gaps")
        yield episode_index, list(rows)


def normalize_for_processor(output, scope, module):
    train_splits = {"pilot_TEST_ONLY": "pilot", "main_train": "train", "initial_train": "train"}
    require(scope in train_splits, "Policy statistics must come from an approved Train or TEST_ONLY scope")
    path = output / module / train_splits[scope]
    stats = read_json(path / "g3-stats.json")[scope]["features"]
    values = {key: {"mean": feature["mean"], "std": feature["processor_std"]}
              for key, feature in stats.items()}
    if module == "C":
        values["observation.state"]["mean"][-2:] = [0, 0]
        values["observation.state"]["std"][-2:] = [1, 1]
    for key in IMAGE_KEYS.values():
        for metric in ("mean", "std"):
            values[key][metric] = [[[number]] for number in values[key][metric]]
    return values


def verify_validation_processing(root, output, examples):
    """Exercise official CPU processor with actual Validation and Train-only stats."""
    import torch
    from torch.utils.data import DataLoader
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.processor_act import make_act_pre_post_processors

    evidence = root / f"TEST_ONLY_validation_stat_isolation_{time.time_ns()}"
    evidence.mkdir()
    results = {}
    for module, dataset in examples.items():
        fixture_stats = evidence / module / "train" / "g3-stats.json"
        fixture_stats.parent.mkdir(parents=True)
        training_stats = output / module / "train" / "g3-stats.json"
        shutil.copy2(training_stats, fixture_stats)
        val_original = output / module / "val" / "meta" / "stats.json"
        val_copied = evidence / module / "val" / "meta" / "stats.json"
        val_copied.parent.mkdir(parents=True)
        shutil.copy2(val_original, val_copied)
        baseline = normalize_for_processor(evidence, "main_train", module)
        if digest(val_original) != digest(val_copied):
            raise ValueError("Validation fixture differs before the deliberate edit")
        original_val = read_json(val_copied)
        original_val["observation.state"]["mean"][0] += 100.0
        alternate = val_copied.with_suffix(".tmp")
        write_json(alternate, original_val)
        alternate.replace(val_copied)
        for scope in ("initial_train", "main_train"):
            require(normalize_for_processor(output, scope, module)
                    == normalize_for_processor(evidence, scope, module), "Validation altered Train statistics")
        require(normalize_for_processor(evidence, "main_train", module) == baseline,
                "Validation changed processor statistics")
        state_size = 7 if module == "A" else 9
        config = ACTConfig(
            device="cpu", n_obs_steps=1, chunk_size=20, n_action_steps=4,
            temporal_ensemble_coeff=None, pretrained_backbone_weights=None,
            input_features={"observation.state": PolicyFeature(FeatureType.STATE, (state_size,)),
                            **{key: PolicyFeature(FeatureType.VISUAL, (3, 256, 256))
                               for key in IMAGE_KEYS.values()}},
            output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        )
        stats = {key: {metric: torch.tensor(value) for metric, value in data.items()}
                 for key, data in baseline.items()}
        processor, inverse = make_act_pre_post_processors(config, stats)
        sample = next(iter(DataLoader(dataset, batch_size=1)))
        require(frozenset(sample) == BATCH_KEYS, "Validation loader included a non-policy value")
        processed = processor(sample)
        for key in FEATURE_KEYS:
            manual = (sample[key] - stats[key]["mean"]) / (stats[key]["std"] + 1e-8)
            torch.testing.assert_close(processed[key], manual, atol=1e-6, rtol=0)
        if module == "C":
            torch.testing.assert_close(processed["observation.state"][:, -2:],
                                       sample["observation.state"][:, -2:], atol=0, rtol=0)
        torch.testing.assert_close(inverse(processed["action"]), sample["action"], atol=1e-6, rtol=0)
        results[module] = {"train_stats_sha256": digest(training_stats),
                           "validation_stats_original_sha256": digest(val_original),
                           "validation_stats_mutated_sha256": digest(val_copied),
                           "fixture": val_copied.relative_to(root).as_posix()}
    return results


def audit_b(root, path, by_id):
    rows = ledger(path, "inputs")
    ids = expected_ids(by_id, "B")
    require([x["assignment"] for x in rows] == ids
            and [x["assignment"] for x in ledger(path, "labels")] == ids, "Wrong B assignment sequence")
    diagnostics = []
    for spec, attempt, result in by_id.values():
        if spec["id"] not in ids:
            diagnostics.append(dict(expected_b(root, spec, attempt, result),
                                    reason="same_group" if result["eligible"] else result["failure"]))
    require(ledger(path, "diagnostics") == diagnostics, "Incorrect B diagnostics")
    labels = {label["assignment"]: label["y"] for label in ledger(path, "labels")}
    require(len(rows) == len(labels) == len({row["group"] for row in rows}), "Duplicate B rows or incorrect labels")
    statistics = defaultdict(IndependentStats)
    for row in rows:
        spec, attempt, result = by_id[row["assignment"]]
        require(row == expected_b(root, spec, attempt, result) and result["eligible"],
                "B image reference differs from raw captures")
        require(labels[row["assignment"]] == int(spec["variant"] != 0), "B label differs from physical part")
        images, mask = b_sample(root, row)
        with ZipFile(attempt / "frames.zip") as archive:
            for slot, image in zip(expected_b(root, spec, attempt, result)["slots"], images, strict=True):
                np.testing.assert_array_equal(image, open_image(archive, slot["filename"]))
        require(mask.all(), "Eligible B rows must contain both real faces")
        for scope in learned_scopes(spec):
            for slot, image in zip(row["slots"], images, strict=True):
                statistics[scope].add(slot["capture_id"], {"observation.images.inspect": image})
    stored = read_json(path / "g3-stats.json")
    require(set(stored) == set(statistics), "Wrong B normalization scopes")
    for scope, values in statistics.items():
        values.check(stored[scope], "B", "pilot" if scope == "pilot_TEST_ONLY" else "train",
                     scope, path / "g3-stats.json")
    return rows, labels


def compare_pilot_pairs(episodes):
    groups = defaultdict(list)
    for row, path, result in episodes:
        groups[row["group"]].append((row, path, result))
    reports = []
    for group, ((row1, left, a), (row2, right, b)) in sorted(groups.items()):
        require(row1["seed"] == row2["seed"] and row1["variant"] == row2["variant"]
                and row1["goal"] == 1 - row2["goal"], "Invalid paired pilot inputs")
        report = {"group": group, "variant": row1["variant"], "goals": [row1["goal"], row2["goal"]],
                  "status": [a["status"], b["status"]], "command_step": [a["command_step"], b["command_step"]]}
        require(a["command_step"] == b["command_step"], f"Paired runs changed before destination: {group}")
        step = a["command_step"]
        if step is None:
            report["handoff_comparison"] = "not_reached"
            reports.append(report)
            continue
        a_frames = [row for row in ledger(left, "observations") if row["step"] <= step]
        b_frames = [row for row in ledger(right, "observations") if row["step"] <= step]
        a_hashes, b_hashes = (read_json(p / "frame-hashes.json") for p in (left, right))
        largest_pixel = 0
        unequal_pixels = 0
        max_capture_pixel = 0
        capture_steps = {row["step"] for row in ledger(left, "captures")}
        with ZipFile(left / "frames.zip") as lzip, ZipFile(right / "frames.zip") as rzip:
            for first, second in zip(a_frames, b_frames, strict=True):
                np.testing.assert_allclose(first["q"] + first["velocity"] + [first["gap"]],
                                           second["q"] + second["velocity"] + [second["gap"]], rtol=0, atol=1e-8)
                require(first["step"] == second["step"] and abs(first["sim_time"] - second["sim_time"]) <= 1e-8,
                        "Paired clocks differ before destination")
                for camera in CAMERAS:
                    if a_hashes[first[camera]] != b_hashes[second[camera]]:
                        delta = open_image(lzip, first[camera]).astype(np.int16) - open_image(rzip, second[camera])
                        maximum = int(np.abs(delta).max())
                        largest_pixel = max(largest_pixel, maximum)
                        unequal_pixels += int(np.count_nonzero(delta))
                        if first["step"] in capture_steps:
                            max_capture_pixel = max(max_capture_pixel, maximum)
        a_actions = [row for row in ledger(left, "actions") if row["step"] < step]
        b_actions = [row for row in ledger(right, "actions") if row["step"] < step]
        for first, second in zip(a_actions, b_actions, strict=True):
            np.testing.assert_allclose(first["action"], second["action"], rtol=0, atol=1e-8)
        handoff_a, handoff_b = (ledger(path, "handoff")[0] for path in (left, right))
        for key in ("qpos", "qvel", "ctrl", "pad", "part", "time"):
            np.testing.assert_allclose(handoff_a[key], handoff_b[key], rtol=0, atol=1e-8)
        placement_results = []
        for row, path, summary in ((row1, left, a), (row2, right, b)):
            metrics = read_json(path / "result.json")["metrics"].get("placement", {})
            if summary["eligible"]:
                center = metrics["center"]
                required_y = .32 if row["goal"] == 0 else -.32
                require(metrics["valid"] and abs(center[1] - required_y) <= .11,
                        f"Wrong physical destination: {row['id']}")
            placement_results.append(metrics)
        reports.append({**report, "handoff_comparison": "equal", "max_pixel_difference": largest_pixel,
                        "capture_max_pixel_difference": max_capture_pixel,
                        "unequal_rgb_channels": unequal_pixels,
                        "compared_rgb_channels": len(a_frames) * 2 * 256 * 256 * 3,
                        "precommand_frames": len(a_frames), "placements": placement_results})
    return reports


def gpu_smoke(output, kept, b_rows, labels, root):
    from torch.utils.data import DataLoader
    from sim.g3_cuda import test_act, test_resnet

    gpu_dir = output.parent / f"pilot-gpu-{time.time_ns()}"
    gpu_dir.mkdir()
    versions = read_json(root.parent / "gpu02" / "environment.json")
    results = []
    for module, checked in kept.items():
        dataloader = DataLoader(checked, batch_size=1, num_workers=0)
        started = time.perf_counter()
        iterator = iter(dataloader)
        sample = next(iterator)
        first = time.perf_counter() - started
        require(frozenset(sample) == BATCH_KEYS, "Unexpected keys before ACT processor")
        started = time.perf_counter()
        count = 20
        for _ in range(count):
            next(iterator)
        per_second = count / (time.perf_counter() - started)
        path = output / module / "pilot"
        inputs = {str(path / "links.jsonl"): digest(path / "links.jsonl"),
                  str(output / "COMMITTED.json"): digest(output / "COMMITTED.json"),
                  str(path / "g3-stats.json"): digest(path / "g3-stats.json")}
        result = test_act(module, sample, inputs, versions, gpu_dir,
                          normalization=normalize_for_processor(output, "pilot_TEST_ONLY", module))
        result.update(loader_first_sample_s=first, loader_samples_per_second=per_second)
        results.append(result)
    record = b_rows[0]
    images, mask = b_sample(root, record)
    require(mask.all(), "Pilot GPU requires a real B pair")
    results.append(test_resnet(versions, gpu_dir, actual_images=images,
                               actual_label=labels[record["assignment"]],
                               input_hashes={slot["capture_id"]: slot["sha256"] for slot in record["slots"]}))
    write_json(gpu_dir / "result.json", results)
    return {"path": gpu_dir.relative_to(root).as_posix(), "sha256": digest(gpu_dir / "result.json")}


def audit(root, block, *, cuda=False, output=None):
    import torch

    torch.set_num_threads(1)
    started = time.perf_counter()
    output = output or root / "exports" / block
    episodes = audit_assignments(root, block)
    exported = verify_export(root, output, block)
    all_ids = [result["episode"] for _, _, result in episodes]
    require(len(set(all_ids)) == len(all_ids), "Shared actual episode UUIDs across assignments")
    by_id = {row["id"]: (row, attempt, result) for row, attempt, result in episodes}
    splits = ("pilot",) if block == "pilot" else ("train", "val")
    kept, checks, validation_examples = {}, {}, {}
    for split in splits:
        for module in ("A", "C"):
            checked, details = audit_policy(root, output / module / split, module, split, by_id)
            if split == "pilot":
                kept[module] = checked
            if split == "val":
                validation_examples[module] = checked
            checks[f"{module}/{split}"] = details
            print(json.dumps({"policy_audit": f"{module}/{split}", **details}), flush=True)
    rows, labels = audit_b(root, output / "B", by_id)
    result = {"block": block, "reload_pid": os.getpid(), "export_pid": exported["exported_by_pid"],
              "export_manifest": str(output / "COMMITTED.json"), "policy": checks, "b_pairs": len(rows),
              "eligible": sum(result["eligible"] for _, _, result in episodes)}
    if block == "pilot":
        paired = compare_pilot_pairs(episodes)
        result["paired_comparison"] = paired
        result["gpu"] = gpu_smoke(output, kept, rows, labels, root) if cuda else "NOT_RUN"
        raw_sum = sum(summary["raw_bytes"] for _, _, summary in episodes)
        derived = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
        raw_projection = int(raw_sum / len(episodes) * 250)
        parq_projection = int(derived / len(episodes) * 250)
        result["capacity"] = {"pilot_raw_bytes": raw_sum, "pilot_derived_bytes": derived,
                              "remaining_raw_projection_bytes": raw_projection,
                              "remaining_derived_projection_bytes": parq_projection,
                              "free_bytes": shutil.disk_usage(root).free,
                              "projected_remaining_with_audit_bytes": raw_projection + 3 * parq_projection + 20*2**30}
    else:
        result["validation_stat_isolation"] = verify_validation_processing(root, output, validation_examples)
    result["wall_seconds"] = time.perf_counter() - started
    path = output.parent / f"{block}-reload-{time.time_ns()}.json"
    write_json(path, result)
    print(json.dumps({"audit": str(path), "frames": checks, "b_pairs": len(rows)}), flush=True)
    return path
