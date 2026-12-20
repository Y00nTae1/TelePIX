"""G3 LeRobot image export, phase-safe ACT loader and independent raw links."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

from sim.g3_raw import CAMERAS, check_observation_files, committed_for, ledger, inspect_attempt, marker, open_image, require
from sim.g3_split import digest, load_placements, read_json, write_json


IMAGE_KEYS = {camera: f"observation.images.{camera}" for camera in CAMERAS}
FEATURE_KEYS = frozenset((*IMAGE_KEYS.values(), "observation.state", "action"))
BATCH_KEYS = FEATURE_KEYS | {"action_is_pad"}
FPS = 20
CHUNK = 20


def json_line(stream, row):
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def lerobot_class():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from importlib.metadata import version
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    require(version("lerobot") == "0.4.4", "Expected LeRobot 0.4.4")
    return LeRobotDataset


def references(root, block):
    episodes = []
    for row in load_placements(root, block):
        attempt = committed_for(root, row, verify=False)
        require(attempt is not None, f"No complete attempt for scheduled {row['id']}")
        commands = ledger(attempt, "command")
        cut = commands[0]["step"] if commands else None
        recorded = marker(attempt, verify=False)["summary"]["command_step"]
        require(type(cut) is type(recorded) and cut == recorded,
                f"{attempt}: command_step mismatch measured={cut} recorded={recorded}")
        try:
            check_observation_files(read_json(attempt / "result.json"), ledger(attempt, "observations"))
        except ValueError as exc:
            raise ValueError(f"{attempt}: {exc}") from exc
        episodes.append((row, attempt))
    checked = []
    for row, attempt in episodes:
        marker(attempt)
        checked.append((row, attempt, inspect_attempt(attempt, row, verify_pixels=False)))
    require(len({result["episode"] for _, _, result in checked}) == len(checked), "Shared episode IDs")
    return checked


def state_vector(observation, module, goal=None):
    q_gap = observation["q"] + [observation["gap"]]
    if module == "C":
        require(type(goal) is int and goal in (0, 1), "C state requires an explicit motion goal")
        q_gap.extend([int(goal == 0), int(goal == 1)])
    else:
        require(module == "A" and goal is None, "A state cannot contain a Sort goal")
    return np.array(q_gap, np.float32)


def raw_samples(attempt, module, command_step):
    observations = {row["frame_id"]: row for row in ledger(attempt, "observations")}
    actions = ledger(attempt, "actions")
    transitions = ledger(attempt, "transitions")
    command = ledger(attempt, "command")[0]["goal"] if module == "C" else None
    selected = [(action, transition) for action, transition in zip(actions, transitions, strict=True)
                if (action["step"] < command_step) == (module == "A")]
    require(bool(selected), f"Empty {module} for {attempt}")
    remaining = 0
    last_phase = None
    for action, transition in reversed(selected):
        require(action["action_id"] == transition["action_id"] and transition["applied_steps"] == 25
                and not transition.get("incomplete")
                and transition["next_frame_id"] in observations,
                f"Invalid or incomplete transition in model export: {attempt}")
        phase = action["phase"]
        remaining = remaining + 1 if phase == last_phase else 1
        action["remaining"] = remaining
        last_phase = phase
    for action, _ in selected:
        observation = observations[action["frame_id"]]
        yield observation, action, state_vector(observation, module, command)


def features(module):
    state_size = 7 if module == "A" else 9
    return {
        **{key: {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channels"]}
           for key in IMAGE_KEYS.values()},
        "observation.state": {"dtype": "float32", "shape": (state_size,), "names": None},
        "action": {"dtype": "float32", "shape": (7,), "names": None},
    }


def chunk_targets(actions, index, remaining):
    require(remaining > 0 and index >= 0 and index + remaining <= len(actions), "Invalid chunk bounds")
    length = min(CHUNK, remaining)
    chunk = np.empty((CHUNK, 7), dtype=np.float32)
    chunk[:length] = actions[index:index + length]
    chunk[length:] = chunk[length - 1]
    return chunk, np.arange(CHUNK) >= length


class Moments:
    """Population moments over original float features and 8-bit image pixels."""

    def __init__(self):
        self.count = 0
        self.sum = 0
        self.squares = 0

    def add(self, value, *, rgb=False):
        if rgb:
            data = value.reshape(-1, 3).astype(np.int32)
            self.count += len(data)
            self.sum += data.sum(axis=0, dtype=np.int64)
            self.squares += (data * data).sum(axis=0, dtype=np.int64)
        else:
            self.count += 1
            self.sum += value.astype(np.float64)
            self.squares += np.square(value.astype(np.float64))

    def finish(self, rgb):
        require(self.count > 0, "Cannot normalize an empty dataset")
        scale = 255 if rgb else 1
        mean = self.sum / (self.count * scale)
        variance = self.squares / (self.count * scale * scale) - np.square(mean)
        std = np.sqrt(np.maximum(0, variance))
        constant = std <= 1e-10
        return {"count": self.count, "mean": mean.tolist(), "std": std.tolist(),
                "constant": constant.tolist(),
                "processor_std": np.where(constant, 1.0, std).tolist()}


class Stats:
    def __init__(self, keys):
        self.features = {key: Moments() for key in keys}
        self.ids = hashlib.sha256()

    def add(self, identity, sample):
        self.ids.update((identity + "\n").encode())
        for key, moments in self.features.items():
            if key in sample:
                moments.add(sample[key], rgb=key.startswith("observation.images."))

    def finish(self):
        return {"inputs_sha256": self.ids.hexdigest(), "algorithm_sha256": digest(Path(__file__)),
                "features": {key: moments.finish(key.startswith("observation.images."))
                             for key, moments in self.features.items()}}


def learned_scopes(row):
    if row["split"] == "pilot":
        return ("pilot_TEST_ONLY",)
    if row["split"] == "train":
        return ("main_train", "initial_train") if row["block"] == "initial50" else ("main_train",)
    return ()


def export_policy(output, root, module, split, episodes, *, interrupt=False):
    dataset_root = output / module / split
    dataset = lerobot_class().create(
        repo_id=f"telepix-local/g3-{module.lower()}-{split}", root=dataset_root, fps=FPS,
        features=features(module), use_videos=False, robot_type="Doosan A0912 and Robotiq 2F-85",
        video_backend="pyav", image_writer_threads=0,
    )
    statistics = defaultdict(lambda: Stats(FEATURE_KEYS))
    index = 0
    groups = set()
    started = time.perf_counter()
    with (dataset_root / "links.jsonl").open("x", encoding="utf-8") as links:
        for row, attempt, result in episodes:
            if module == "A" and row["group"] in groups:
                continue
            groups.add(row["group"])
            episode_index = dataset.meta.total_episodes
            with ZipFile(attempt / "frames.zip") as archive:
                for frame_index, (observation, action, state) in enumerate(
                        raw_samples(attempt, module, result["command_step"])):
                    filename = {camera: f"{result['episode']}_{action['step']:05d}_{camera}.png"
                                for camera in CAMERAS}
                    sample = {IMAGE_KEYS[camera]: open_image(archive, filename[camera]) for camera in CAMERAS}
                    sample["observation.state"] = state
                    sample["action"] = np.array(action["action"], np.float32)
                    identity = f"{result['episode']}/{observation['frame_id']}/{action['action_id']}"
                    for scope in learned_scopes(row):
                        statistics[scope].add(identity, sample)
                    dataset.add_frame({**sample, "task": "Expert Scan" if module == "A" else "Expert Sort"})
                    json_line(links, {
                        "index": index, "episode_index": episode_index, "frame_index": frame_index,
                        "timestamp": frame_index / FPS, "assignment": row["id"], "episode": result["episode"],
                        "attempt": attempt.relative_to(root).as_posix(), "step": action["step"],
                        "frame_id": observation["frame_id"], "action_id": action["action_id"],
                        "phase": action["phase"], "remaining": action["remaining"], "image": filename,
                    })
                    index += 1
            dataset.save_episode()
            links.flush()
            print(f"Exported {module}/{split} episode {episode_index} ({row['id']}); {index} rows", flush=True)
            if interrupt:
                os._exit(94)
    dataset.finalize()
    write_json(dataset_root / "g3-stats.json", {key: value.finish() for key, value in statistics.items()})
    return {"episodes": dataset.meta.total_episodes, "frames": index,
            "seconds": time.perf_counter() - started}


def b_row(root, row, attempt, result):
    observations = {obs["frame_id"]: obs for obs in ledger(attempt, "observations")}
    indexed = {capture["face"]: capture for capture in ledger(attempt, "captures")}
    slots = []
    frame_hashes = read_json(attempt / "frame-hashes.json") if indexed else {}
    for face in (1, 2):
        capture = indexed.get(face)
        if not capture:
            slots.append(None)
            continue
        filename = f"{result['episode']}_{capture['step']:05d}_inspect.png"
        require(observations[capture["frame_id"]]["inspect"] == filename, "B capture camera mismatch")
        slots.append({"capture_id": capture["capture_id"], "frame_id": capture["frame_id"],
                      "filename": filename, "sha256": frame_hashes[filename]})
    return {"assignment": row["id"], "group": row["group"], "split": row["split"],
            "block": row["block"], "episode": result["episode"],
            "attempt": attempt.relative_to(root).as_posix(), "slots": slots,
            "mask": [slot is not None for slot in slots]}


def b_sample(root, record):
    slots = record["slots"]
    mask = np.array([slot is not None for slot in slots], dtype=bool)
    require(mask.tolist() == record["mask"] and len(slots) == 2, "Invalid B file-availability mask")
    images = np.zeros((2, 256, 256, 3), dtype=np.uint8)
    if mask.any():
        with ZipFile(root / record["attempt"] / "frames.zip") as archive:
            for index, slot in enumerate(slots):
                if slot is None:
                    continue
                filename = slot["filename"]
                require(hashlib.sha256(archive.read(filename)).hexdigest() == slot["sha256"],
                        f"B capture RGB digest mismatch: {slot['capture_id']}")
                images[index] = open_image(archive, filename)
    return images, mask


def export_b(output, root, episodes):
    target = output / "B"
    target.mkdir()
    groups = set()
    statistics = defaultdict(lambda: Stats(("observation.images.inspect",)))
    with ((target / "inputs.jsonl").open("x", encoding="utf-8") as inputs,
          (target / "labels.jsonl").open("x", encoding="utf-8") as labels,
          (target / "diagnostics.jsonl").open("x", encoding="utf-8") as diagnostics):
        for row, attempt, result in episodes:
            record = b_row(root, row, attempt, result)
            if not result["eligible"] or row["group"] in groups:
                json_line(diagnostics, {**record, "reason": "same_group" if result["eligible"] else result["failure"]})
                continue
            require(all(record["mask"]), f"Eligible B pair missing a capture: {row['id']}")
            groups.add(row["group"])
            json_line(inputs, record)
            json_line(labels, {"assignment": row["id"], "y": int(row["variant"] != 0)})
            scopes = learned_scopes(row)
            if scopes:
                images, _ = b_sample(root, record)
                for scope in scopes:
                    for slot, image in zip(record["slots"], images, strict=True):
                        statistics[scope].add(slot["capture_id"], {"observation.images.inspect": image})
    write_json(target / "g3-stats.json", {key: value.finish() for key, value in statistics.items()})
    return len(groups)


def export(root, block, output=None, *, interrupt=False):
    started = time.perf_counter()
    episodes = references(root, block)
    output = output or root / "exports" / block
    output.mkdir(parents=True)
    counts = {}
    for split in ("pilot",) if block == "pilot" else ("train", "val"):
        selected = [(row, attempt, result) for row, attempt, result in episodes
                    if row["split"] == split and result["eligible"]]
        require(bool(selected), f"No eligible complete trajectories in {split}")
        for module in ("A", "C"):
            counts[f"{module}/{split}"] = export_policy(output, root, module, split, selected,
                                                       interrupt=interrupt)
    counts["B"] = export_b(output, root, episodes)
    files = {p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(output / "COMMITTED.json", {"block": block, "counts": counts, "files": files,
                                           "wall_seconds": time.perf_counter() - started,
                                           "exported_by_pid": os.getpid(), "python": sys.executable,
                                           "plan_sha256": digest(root / "plan-hashes.json")})
    return output


def load_policy(path, module, split):
    info = read_json(path / "meta" / "info.json")
    require(info["fps"] == FPS and info["codebase_version"] == "v3.0"
            and not any(f["dtype"] == "video" for f in info["features"].values())
            and any(path.glob("data/chunk-*/*.parquet")), f"Invalid local LeRobot image data: {path}")
    return lerobot_class()(f"telepix-local/g3-{module.lower()}-{split}", root=path,
                            download_videos=False, video_backend="pyav")


class ActDataset:
    """Read LeRobot observations and constrain target windows to recorded phases."""

    def __init__(self, dataset, links):
        self.dataset = dataset
        self.links = links
        self.actions = np.asarray(dataset.hf_dataset.with_format("numpy", columns=["action"])[:]["action"],
                                  dtype=np.float32)
        require(len(self.actions) == len(links) == len(dataset), "LeRobot physical link count differs")

    def __len__(self):
        return len(self.links)

    def __getitem__(self, index):
        import torch

        sample = self.dataset[index]
        row = self.links[index]
        chunk, pad = chunk_targets(self.actions, index, row["remaining"])
        result = {key: sample[key] for key in FEATURE_KEYS if key != "action"}
        return {**result, "action": torch.from_numpy(chunk), "action_is_pad": torch.from_numpy(pad)}
