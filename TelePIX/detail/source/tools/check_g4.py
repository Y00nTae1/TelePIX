"""Stage G4. Each command owns a fresh output directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

from sim.g3_raw import require
from sim.g3_split import write_json
from sim.g4_data import CONFIG, HERE, MASKS, Sources, config
from sim.g4_model import Decision


def inputs(src, out):
    torch.manual_seed(410041)
    model = Decision(src.stats).eval()
    mean, std = (np.asarray(src.stats[k], np.float32).reshape(1, 3, 1, 1)
                 for k in ("mean", "processor_std"))
    with (out / "inputs.jsonl").open("x") as f:
        for key in src.rows:
            ref = src.sample(key, False)
            for _ in range(2):
                fast = src.sample(key)
                for x, y in zip(ref, fast, strict=True):
                    np.testing.assert_array_equal(x, y)
            x, mask = src.batch([key], "11", "cpu")
            manual = (ref[0].transpose(0, 3, 1, 2).astype(np.float32) / 255 - mean) / std
            actual = model.normalize(x[mask]).numpy()
            np.testing.assert_array_equal(actual, manual)
            f.write(json.dumps(dict(key=key, mask=ref[1].tolist(),
                                    rgb=hashlib.sha256(ref[0]).hexdigest(),
                                    tensor=hashlib.sha256(actual.tobytes()).hexdigest(),
                                    max_error=0))+"\n")
    keys = src.ids["train"][:4]
    x, mask = src.batch(keys, "11", "cpu")
    clean = model.predict(x, mask)
    invalid = torch.tensor(list(MASKS.values()))
    seen = []
    hook = model.register_forward_pre_hook(lambda _, args: seen.append([str(a.dtype) for a in args]))
    mixed = model.predict(x, invalid)
    require([v["status"] for v in mixed] == ["PUBLISHED", "INCOMPLETE", "INCOMPLETE", "UNOBSERVED"],
            "Mixed batch statuses")
    require(model.predict(x.flip(0), mask.flip(0))[::-1] == clean, "Order changed prediction")
    require(model.predict(x.flip(1), mask.flip(1)) == clean, "Slot order changed prediction")
    hook.remove()
    write_json(out / "mask.json", dict(TEST_ONLY=True, mixed=mixed, forward=seen,
                                       sources=src.version, counts=dict(src.counts), session=src.session))
    runpy.run_path(str(HERE / "tests/test_g4_inputs.py"))["probe"](src, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inputs", "resume-smoke", "train", "compare", "evaluate"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--role", choices=("implementation", "qa", "reviewer"), default="implementation")
    args = parser.parse_args()
    require(args.config.resolve() == CONFIG, "Unexpected config path")
    config(args.config)
    require((args.command in {"compare", "evaluate"}) == bool(args.checkpoint), "Checkpoint argument")
    require(not args.resume or args.command == "train", "Resume is for training only")
    require(not args.out.resolve().is_relative_to(args.root.resolve()), "Do not write to input")
    args.out.mkdir(parents=True)
    torch.set_num_threads(2)
    t = time.perf_counter()
    with Sources(args.root, role=args.role) as src:
        print(json.dumps(dict(verified_s=src.verify_seconds, counts=src.counts, pid=os.getpid())), flush=True)
        if args.command == "inputs":
            inputs(src, args.out)
        elif args.command in ("resume-smoke", "train"):
            from sim.g4_train import execute
            execute(src, args)
        else:
            from sim.g4_eval import evaluate
            evaluate(src, args)
        write_json(args.out / "complete.json", dict(command=args.command, counts=dict(src.counts),
                                                   source=src.version, seconds=time.perf_counter()-t))


if __name__ == "__main__":
    main()
