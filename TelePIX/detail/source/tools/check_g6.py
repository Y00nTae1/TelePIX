"""ACT-Sort commands. Import only the active interpreter's modules."""
import argparse
import os
from pathlib import Path
import time

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["inputs", "resume-smoke", "train", "compare", "rollout", "metrics"])
    for name in ("root", "cache", "out", "inputs", "smoke", "checkpoint", "resume",
                 "python-ml", "schedule", "run"):
        p.add_argument("--" + name, type=Path, required=name == "out")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    if a.command == "metrics":
        from sim.g6_eval import metrics
        return metrics(a)
    if a.command == "rollout":
        from sim.g6_rollout import rollout
        return rollout(a)
    if a.command == "inputs":
        a.inputs = a.out
    if a.command in ("inputs", "compare"):
        temp = a.cache.parent / f"hf_{a.command}_{time.time_ns()}"
        temp.mkdir()
        print("Session HF", temp, flush=True)
        os.environ.update(HF_HOME=str(temp), HF_DATASETS_CACHE=str(temp / "cache"),
                          HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    import torch
    torch.set_num_threads(2)
    if a.command == "inputs":
        from sim.g6_data import Sources, build
        with Sources(a.root, a.cache, a.inputs) as src:
            build(src, a.out)
    else:
        from sim.g6_train import execute
        execute(a)


if __name__ == "__main__":
    main()

