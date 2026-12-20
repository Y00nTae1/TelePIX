"""Deterministic allocation and executable split boundaries for G3."""
from collections import Counter, defaultdict
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np


COLLECT_BLOCKS = ("pilot-first", "pilot-paired", "initial50", "main-rest150", "val50")
COLLECT_SPLITS = dict(zip(COLLECT_BLOCKS, ("pilot", "pilot", "train", "train", "val")))
PLANNED_BLOCKS = ("pilot-first", "initial50", "main-rest150", "val50", "test-reserved")
EXPECTED_COUNTS = dict(zip(COLLECT_BLOCKS, (10, 10, 50, 150, 50)))
EXPECTED_COUNTS["test-reserved"] = 100


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def difficulty(x, y, yaw):
    scaled = max(abs(x - 550) * 120, abs(y) * 100)
    return ("near" if scaled <= 6000 else "middle" if scaled <= 9600 else "outer",
            "low" if abs(yaw) <= 50 else "middle" if abs(yaw) <= 100 else "high")


def rng(seed, stream):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, stream])))


def assign(spec, name, used, redraws):
    block = spec["blocks"][name]
    split = block["split"]
    first_seed = spec["seed_start"][split] + block["offset"]
    variants = np.repeat(np.arange(3), block["variants"])
    rng(first_seed, spec["streams"]["variant"]).shuffle(variants)
    goals_rng = rng(first_seed, spec["streams"]["goal"])
    goals_by_variant = {}
    for variant, (count, odd) in enumerate(zip(block["variants"], block["odd_extra_goal"])):
        if (count % 2 and odd not in (0, 1)) or (not count % 2 and odd is not None):
            raise ValueError(f"Invalid balanced goal rule for {name}, variant {variant}")
        goals = [0, 1] * (count // 2)
        if odd is not None:
            goals.append(odd)
        goals_rng.shuffle(goals)
        goals_by_variant[variant] = iter(goals)
    output = []
    bounds = list(spec["grid"][key] for key in ("x_mm", "y_mm", "yaw_tenth_deg"))
    for offset, variant in enumerate(map(int, variants)):
        index = block["offset"] + offset
        seed = first_seed + offset
        placement_rng = rng(seed, spec["streams"]["placement"])
        while True:
            x, y, yaw = (int(placement_rng.integers(low, high + 1)) for low, high in bounds)
            if (x, y) not in used:
                break
            redraws.append({"split": split, "seed": seed, "rejected": [x, y, yaw],
                            "reason": "xy_already_reserved"})
        used.add((x, y))
        goal = next(goals_by_variant[variant])
        location_bin, yaw_bin = difficulty(x, y, yaw)
        output.append({
            "id": f"{split}-{index:03d}-g{goal}", "split": split, "block": name,
            "index": index, "seed": seed, "group": f"{x},{y}", "x_mm": x, "y_mm": y,
            "yaw_tenth_deg": yaw, "variant": variant, "goal": goal,
            "location_bin": location_bin, "yaw_bin": yaw_bin,
            "execution": "RESERVED" if split == "test" else "NOT_RUN",
        })
    return output


def validate_placement(row):
    fields = ("x_mm", "y_mm", "yaw_tenth_deg", "variant", "goal", "seed", "index")
    if any(type(row[key]) is not int for key in fields):
        raise ValueError("G3 placement, goal, variant, index and seed must be integers")
    x, y, yaw, variant, goal, seed, index = (row[key] for key in fields)
    if not (450 <= x <= 650 and -120 <= y <= 120 and -150 <= yaw <= 150):
        raise ValueError("Placement outside the approved grid")
    if variant not in (0, 1, 2) or goal not in (0, 1) or seed < 0 or index < 0:
        raise ValueError("Invalid variant, goal, seed or index")
    if row["group"] != f"{x},{y}" or (row["location_bin"], row["yaw_bin"]) != difficulty(x, y, yaw):
        raise ValueError("Invalid placement group or difficulty")
    return x / 1000, y / 1000, yaw / 10


def validate_executable(row):
    if (row["block"] not in COLLECT_SPLITS or row["split"] != COLLECT_SPLITS[row["block"]]
            or row["execution"] != "NOT_RUN"):
        raise ValueError("G3 may execute only planned development assignments")
    return validate_placement(row)


def validate_rows(rows, spec):
    groups, seeds, ids = {}, {}, set()
    blocks, by_split = defaultdict(list), defaultdict(dict)
    prior_xy = set(tuple(xy) for xy in spec["prior_xy_mm"])
    for row in rows:
        validate_placement(row)
        split, block, seed, group = (row[key] for key in ("split", "block", "seed", "group"))
        rule = spec["blocks"]["pilot-first" if block == "pilot-paired" else block]
        if (split != rule["split"] or seed != spec["seed_start"][split] + row["index"]
                or not rule["offset"] <= row["index"] < rule["offset"] + sum(rule["variants"])):
            raise ValueError(f"Assignment outside the block: {row}")
        canonical_id = f"{split}-{row['index']:03d}-g{row['goal']}"
        execution = "RESERVED" if split == "test" else "NOT_RUN"
        if row["id"] != canonical_id or row["id"] in ids or row["execution"] != execution:
            raise ValueError(f"Invalid or duplicate planned episode: {row}")
        ids.add(row["id"])
        placement = (row["x_mm"], row["y_mm"])
        if placement in prior_xy or seed in spec["prior_seeds"]:
            raise ValueError(f"Prior-stage placement or seed reused: {row}")
        identity = (split, row["index"], seed, group, row["yaw_tenth_deg"], row["variant"])
        if groups.setdefault(group, identity) != identity or seeds.setdefault(seed, identity) != identity:
            raise ValueError(f"Cross-group or cross-split duplicate: {row}")
        blocks[block].append(row)
        by_split[split][group] = placement
    if {name: len(items) for name, items in blocks.items()} != EXPECTED_COUNTS:
        raise ValueError("Unexpected batch counts")
    for name in PLANNED_BLOCKS:
        rule = spec["blocks"][name]
        counts = Counter((r["variant"], r["goal"]) for r in blocks[name])
        for variant, (count, odd) in enumerate(zip(rule["variants"], rule["odd_extra_goal"])):
            for goal in (0, 1):
                if counts[variant, goal] != count // 2 + int(odd == goal):
                    raise ValueError(f"Goal allocation mismatch: {name}, {variant}, {goal}")
    for first, paired in zip(blocks["pilot-first"], blocks["pilot-paired"], strict=True):
        omitted = {"id", "goal", "block"}
        if ({k: v for k, v in first.items() if k not in omitted}
                != {k: v for k, v in paired.items() if k not in omitted}
                or paired["goal"] != 1 - first["goal"]):
            raise ValueError(f"Bad pilot pair: {first['id']}")
    if {key: len(value) for key, value in by_split.items()} != {"pilot": 10, "train": 200, "val": 50, "test": 100}:
        raise ValueError("Duplicate or missing placements")
    nearest = {}
    for left, right in combinations(sorted(by_split), 2):
        a = np.array(list(by_split[left].values()), dtype=np.int64)
        b = np.array(list(by_split[right].values()), dtype=np.int64)
        delta = a[:, None, :] - b[None, :, :]
        nearest[f"{left}/{right}"] = float(np.sqrt(np.sum(delta * delta, axis=-1).min()))
    return {"unique_placements": len(groups), "unique_seeds": len(seeds),
            "nearest_cross_split_mm": nearest, "cross_split_duplicates": 0,
            "blocks": {key: distribution(value) for key, value in blocks.items()}}


def distribution(rows):
    keys = ("location_bin", "yaw_bin", "variant", "goal")
    by_cell = Counter(tuple(row[key] for key in keys) for row in rows)
    return [{**dict(zip(keys, cell)), "count": count} for cell, count in sorted(by_cell.items())]


def make_plan(config, out):
    spec = read_json(config)
    if np.__version__ != spec["numpy"] or spec["bit_generator"] != "PCG64":
        raise ValueError(f"Plan generation requires NumPy {spec['numpy']} PCG64; got {np.__version__}")
    used, redraws = set(map(tuple, spec["prior_xy_mm"])), []
    blocks = {name: assign(spec, name, used, redraws) for name in PLANNED_BLOCKS}
    pair = []
    for row in blocks["pilot-first"]:
        goal = 1 - row["goal"]
        pair.append({**row, "id": f"pilot-{row['index']:03d}-g{goal}", "goal": goal,
                     "block": "pilot-paired"})
    blocks["pilot-paired"] = pair
    production = [row for name in COLLECT_BLOCKS for row in blocks[name]]
    reservation = blocks["test-reserved"]
    summary = validate_rows(production + reservation, spec)
    out.mkdir(parents=True)
    for name, value in {
        "config.json": spec, "placements.json": production, "test-reservation.json": reservation,
        "split-summary.json": {**summary, "redraws": redraws, "source_config_sha256": digest(config)},
    }.items():
        write_json(out / name, value)
    hashes = {path.name: digest(path) for path in sorted(out.glob("*.json"))}
    write_json(out / "plan-hashes.json", hashes)
    print(json.dumps(hashes, sort_keys=True))


def load_placements(root, block):
    allowed = (*COLLECT_BLOCKS, "pilot", "development")
    if block not in allowed:
        raise ValueError(f"G3 execution accepts only development blocks: {block}")
    hashes = read_json(root / "plan-hashes.json")
    for filename in ("placements.json", "config.json"):
        if digest(root / filename) != hashes[filename]:
            raise ValueError(f"Plan SHA mismatch: {filename}")
    choices = {
        "pilot": COLLECT_BLOCKS[:2],
        "development": COLLECT_BLOCKS[2:],
    }.get(block, (block,))
    rows = read_json(root / "placements.json")
    for row in rows:
        validate_executable(row)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate executable episode ID")
    selected = [row for row in rows if row["block"] in choices]
    if len(selected) != sum(EXPECTED_COUNTS[name] for name in choices):
        raise ValueError("Wrong number of selected assignments")
    return selected
