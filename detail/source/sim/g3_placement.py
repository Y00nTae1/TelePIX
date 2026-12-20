"""G3 placement reconstruction from post-integration contact samples, in SI units."""
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from sim.g3_raw import handoff_gap, ledger, require
from sim.g3_split import read_json

# Compiled MuJoCo 3.3.7 models in variant order. The second hash binds the
# geometry assets, simulation code and configs independently of G3 consumers.
MODELS = ("e7e3b225bb0e92bdb6e8836232ff2302b8d09ef5785b44901bffe54484452fdc",
          "c5c1e1f58d48aa7acfab40b00b60d3a80113e1bbfac6f71542675ba5c6506eda",
          "57c10268843b396ab0b3bc1161e9c7a6f86c38543c806f810ea9e00fc5e5a298")
SOURCES = "87c7ddedd4020f7b59a606c0dabffd1e49b8413045024c076c4650cf5b437280"
PADS = {63: 0, 64: 0, 51: 1, 52: 1}
FLOORS = (1, 6)
CORNERS = np.array(list(itertools.product((-.04, .04), (-.02, .02), (-.018, .018))))


def binding(meta, row):
    files = {k.replace(chr(92), "/"): v for k, v in meta["files"].items()}
    physics = {k: v for k, v in files.items() if not k.startswith("sim/g3")}
    config = Path(__file__).resolve().parents[1] / "configs/g2.json"
    variant = row["variant"]
    goal = row["goal"]
    require(type(variant) is int and 0 <= variant < 3 and meta["variant"] == variant
            and type(goal) is int and goal in (0, 1) and meta["goal"] == goal
            and meta["version"] == "3.3.7" and meta["model_sha256"] == MODELS[variant]
            and hashlib.sha256(json.dumps(physics, sort_keys=True).encode()).hexdigest() == SOURCES
            and meta["config_sha256"] == physics["configs/g1.json"]
            and hashlib.sha256(config.read_bytes()).hexdigest() == physics["configs/g2.json"],
            f"{row['id']}/{meta['attempt']}: unknown physical model, target or sources")
    return read_json(config)["bins"][goal], FLOORS[goal], range(67, 77 if variant else 78)


def compare(location, key, actual, expected):
    if type(expected) in (int, bool):
        matches = type(actual) is type(expected) and actual == expected
    elif isinstance(expected, list):
        matches = isinstance(actual, list) and len(actual) == len(expected) and all(
            type(x) in (int, float) and abs(x - y) <= 1e-10 for x, y in zip(actual, expected))
    else:
        matches = type(actual) in (int, float) and abs(actual - expected) <= 1e-10
    if not matches:
        raise ValueError(f"{location}: {key} expected={expected} actual={actual}")


def valid(m, support):
    return bool(m["floor"] and m["max_xy"] < .10 and m["bottom"] >= .009 and m["top"] < .09
                and m["opening"] > .045 and max(support) <= 0
                and m["linear"] < .01 and m["angular"] < .1)


def geometry(q, v, target, floor, support):
    w, x, y, z = q[-4:]
    matrix = np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                       [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                       [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
    center = q[-7:-4]
    points = CORNERS @ matrix.T + center
    m = dict(floor=floor, center=center, max_xy=np.abs(points[:, :2]-target).max(),
             bottom=points[:, 2].min(), top=points[:, 2].max(), opening=handoff_gap(q),
             linear=math.hypot(*v[-6:-3]), angular=math.hypot(*v[-3:]))
    m["valid"] = valid(m, support)
    return m


def contacts(path, meta, controls, evaluations, observations):
    """Decode the time series and bind each integrated state to its action."""
    errors = ledger(path, "physical_error")
    failed = meta["status"] == "FAIL"
    ticks = meta["ticks"]
    normal = meta["last_normal_step"]
    require(type(ticks) is int and type(normal) is int and
            (normal == ticks or (failed and normal == ticks - 1 and errors)), f"{path}: terminal clock")
    if errors:
        error, = errors
        require(failed and error["last_normal_step"] == normal and error["attempted_step"] == normal+1
                and error["failure_stage"] == ("observe" if normal < ticks else "step"),
                f"{path}: inconsistent physical error")
    require(sum(len(c["controls"]) for c in controls) == ticks, f"{path}: ctrl ticks")
    count = 0
    if not (path / "contact.jsonl").exists():
        require(failed and normal == 0, f"{path}: missing contacts")
        return
    with (path / "contact.jsonl").open("rb") as stream:
        for count, line in enumerate(stream, 1):
            c = json.loads(line)
            i, j = divmod(count-1, 25)
            q, v = c["qpos"], c["qvel"]
            if not (count <= ticks and type(c["step"]) is int and c["step"] == count
                    and abs(c["sim_time"] - count * .002) <= 1e-8
                    and c["phase"] == controls[i]["phase"] == observations[i]["phase"]
                    and c["ctrl"] == controls[i]["controls"][j]
                    and len(q) == 21 and len(v) == 20 and len(c["support"]) == 2
                    and all(map(math.isfinite, q+v+c["support"]+[c["gap"]]))
                    and abs(math.hypot(*q[-4:])-1) <= 1e-10):
                raise ValueError(f"{path} contact {count}: clock, phase, state or controls")
            if j == 24 and i < len(evaluations):
                e = evaluations[i]
                require(e["step"] == count and e["phase"] == c["phase"] and e["part"] == q[-7:]
                        and e["q"] == q[:6] and e["ctrl_after"] == c["ctrl"], f"{path}: eval {count}")
                if i+1 < len(observations):
                    obs = observations[i+1]
                    require(obs["step"] == count and obs["q"] == q[:6] and obs["velocity"] == v[:6]
                            and obs["gap"] == c["gap"], f"{path}: post-step observation {count}")
            yield c
    require(normal <= count <= ticks, f"{path}: contact count {count} expected {normal}..{ticks}")


def reconstruct(path, meta, spec, events, controls, evaluations, observations):
    target, floor_id, parts = binding(meta, spec)
    done = meta["status"] == "DONE"
    milestones = ["sort", "before_release", "after_release", "done"]
    series = [e for e in events if e["event"] in milestones]
    require([e["event"] for e in series] == (milestones if done else milestones[:len(series)])
            and all(e["phase"] == "sort" and e["step"] % 25 == 0 for e in series)
            and all(x["step"] < y["step"] for x, y in zip(series, series[1:])),
            f"{path}: release sequence")
    if done:
        require(series[-1] == events[-1] and series[-1]["step"] == meta["ticks"]
                and series[0]["step"] == ledger(path, "command")[0]["step"], f"{path}: Sort clock")
    if done:
        opening = next((a["step"] for a in ledger(path, "actions")
                        if a["phase"] == "sort" and a["action"][-1] < a["ctrl_before"][-1] / 255 - 1e-10), None)
        require(opening == series[1]["step"] and series[2]["step"] == opening + (16 + 6) * 25,
                f"{path}: release clock expected opening at {opening}, measured {series[1]['step']}")
        metrics = meta["metrics"]
        require(min(metrics["grip"]["force"]) > 0 and metrics["lift_ticks"] >= 250
                and all(metrics[f"capture{i}"]["valid"] is True for i in (1, 2)),
                f"{path}: incomplete acquisition or inspection")
    release = series[1]["step"] if len(series) >= 2 else meta["ticks"]
    stable = 0
    last = None
    for c in contacts(path, meta, controls, evaluations, observations):
        tick = c["step"]
        if tick > release:
            support = [0., 0.]
            floor = False
            loc = f"{path} raw {tick}"
            for a, b, dist, force, tangent, friction, vector in c["forces"]:
                require(type(a) is type(b) is int and 0 <= a < parts.stop and 0 <= b < parts.stop
                        and len(vector) == 3 and all(map(math.isfinite, [dist, force, tangent, friction, *vector])),
                        f"{loc}: contact force")
                other = a if b in parts else b if a in parts else None
                if other in PADS:
                    support[PADS[other]] += force
                if other == floor_id:
                    floor = True
            last = geometry(c["qpos"], c["qvel"], target, floor, support)
            compare(loc, "floor", c["floor"], floor)
            compare(loc, "support", c["support"], support)
            compare(loc, "gap", c["gap"], last["opening"])
            stable = stable + 1 if last["valid"] else 0
        if type(c["placed_ticks"]) is not int or c["placed_ticks"] != stable:
            compare(f"{path} raw {tick}", "placed_ticks", c["placed_ticks"], stable)
    reported = meta["metrics"].get("placement")
    if done or reported is not None:
        require(reported is not None and last is not None, f"{path}: missing placement")
        for key, value in dict(last, stable_ticks=stable).items():
            compare(f"{path} raw terminal {meta['ticks']}", key, reported.get(key), value)
    if done:
        require(last["valid"] and stable >= 250, f"{path}: unstable DONE {stable}")
    return done
