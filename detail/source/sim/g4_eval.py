"""G4 evaluation. Persist predictions before the separate physical-label join."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import psutil
import torch

from sim.g3_raw import ledger, require
from sim.g3_split import digest, read_json, write_json
from sim.g4_data import MASKS, Sources, config, tensors
from sim.g4_model import Decision, classify
from sim.g4_train import (BATCH, DEVICE, bce, child, choose, initialize, log,
                          read_state, stamp, sync, validate)


def ratio(n, d):
    require(type(n) is int and type(d) is int and 0 <= n <= d, "Invalid denominator")
    if not d:
        return dict(n=n, d=d, value=None, wilson95=None)
    z = 1.959963984540054
    p = n/d
    q = z*z/d
    mid = (p+q/2)/(1+q)
    delta = z*math.sqrt(p*(1-p)/d+q/(4*d))/(1+q)
    return dict(n=n, d=d, value=p, wilson95=[max(0., mid-delta), min(1., mid+delta)])


def summary(rows):
    planned = len(rows)
    positives = sum(r["y"] for r in rows)
    scored = [r for r in rows if r["defect"] is not None]
    n = len(scored)
    counts = Counter((r["defect"], r["y"]) for r in scored)
    tp, tn, fp, fn = (counts[key] for key in ((True,1), (False,0), (True,0), (False,1)))
    formal = [r for r in scored if r["status"] == "PUBLISHED"]
    return dict(planned=planned, positives=positives, scored=n, formal=len(formal),
                tp=tp, tn=tn, fp=fp, fn=fn,
                accuracy=ratio(tp+tn, n), recall=ratio(tp, tp+fn),
                fpr=ratio(fp, fp+tn), fnr=ratio(fn, tp+fn),
                scoring=ratio(n, planned), coverage=ratio(len(formal), planned),
                correct_planned=ratio(sum(r["correct"] for r in formal), planned),
                detected_planned=ratio(sum(r["y"] and r["defect"] for r in formal), positives),
                diagnostic_rate=ratio(n-len(formal), planned),
                bce=math.fsum(bce(r["logit"], r["y"]) for r in scored)/n if n else None)


def validate_predictions(predictions, expected):
    require([(r["assignment"], r["condition"]) for r in predictions] == expected,
            "Missing, duplicate or unexpected assignment x condition")
    for row in predictions:
        c = row["condition"]
        require(row["mask"] == list(MASKS[c]) and all(type(x) is bool for x in row["mask"]),
                "Mask mismatch")
        if c == "00":
            require(row["status"] == "UNOBSERVED" and
                    all(row[k] is None for k in ("score", "logit", "defect")), "Spurious prediction")
            continue
        z = row["logit"]
        require(row["status"] == ("PUBLISHED" if c == "11" else "INCOMPLETE")
                and row["defect"] is classify(z) and type(row["score"]) is float
                and abs(row["score"]-torch.sigmoid(torch.tensor(z)).item()) <= 2e-7,
                "Prediction status, score or decision mismatch")


def metrics(predictions, truth, ids):
    require(len(ids) in (50, 200), "Incorrect planned denominator")
    validate_predictions(predictions, [(key, c) for c in MASKS for key in ids])
    require(len(ids) == len(set(ids)) == len(truth) and set(ids) == set(truth), "Truth roster differs")
    joined, report = [], {}
    for c in MASKS:
        rows = []
        for pred in predictions:
            if pred["condition"] != c:
                continue
            key = pred["assignment"]
            item = truth[key]
            variant = item["variant"]
            y = int(variant != 0)
            observed = [v["valid"] for v, use in zip(item["optics"], MASKS[c], strict=True) if use]
            missing = len(observed) < 2
            poor = not all(observed)
            category = ("absent_poor" if poor else "absent") if missing else ("poor" if poor else "sufficient")
            row = dict(**pred, y=y, variant=variant, missing=missing, poor=poor,
                       quality=category, defect_hidden=bool(variant and not MASKS[c][variant-1]),
                       correct=None if pred["defect"] is None else pred["defect"] == bool(y))
            rows.append(row)
        joined.extend(rows)
        report[c] = dict(all=summary(rows), by_variant={str(i): summary([r for r in rows if r["variant"] == i])
                                                      for i in range(3)},
                         by_quality={q: summary([r for r in rows if r["quality"] == q])
                                     for q in ("sufficient", "poor", "absent", "absent_poor")})
    base = {r["assignment"]: r["correct"] for r in joined if r["condition"] == "11"}
    for c in ("10", "01"):
        paired = [(base[r["assignment"]], r["correct"]) for r in joined if r["condition"] == c]
        transitions = Counter(paired)
        better, worse = transitions[False, True], transitions[True, False]
        report[c]["paired"] = dict(improved=ratio(better,len(ids)), worsened=ratio(worse,len(ids)),
                                   both_correct=ratio(transitions[True,True],len(ids)),
                                   both_wrong=ratio(transitions[False,False],len(ids)),
                                   accuracy_delta=(better-worse)/len(ids))
    return report, joined


def physical(src, ids):
    truth = {}
    for key in ids:
        p = src.root/src.rows[key]["attempt"]
        meta = read_json(p/"result.json")
        optics = ledger(p, "optics")
        require([r["capture_id"] for r in optics] == [s["capture_id"] for s in src.rows[key]["slots"]]
                and src.labels[key] == int(meta["variant"] != 0), "Evaluation join mismatch")
        truth[key] = dict(variant=meta["variant"], optics=optics)
    return truth


def selected(path, src, cpu=False, full=False):
    run = path.parent
    selection = read_json(run/"selection.json")
    require(Path(selection["checkpoint"]).name == path.name and selection["rule"] == config()["selection"],
            "Unselected model")
    state, marker = read_state(path)
    require(selection["marker"] == marker and state["step"] == selection["epoch"]*25
            and state["history"][-1]["bce"] == selection["bce"], "Wrong model identity")
    model = Decision(src.stats)
    c = config()
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], betas=tuple(c["betas"]),
                            weight_decay=c["weight_decay"], eps=c["eps"])
    validate(state, model, opt, src, False, cpu_review=cpu)
    model.load_state_dict(state["model"], strict=True)
    if full:
        candidates = []
        records = ledger(run, "validation")
        require(len(records) == 20, "Candidate count")
        for epoch, r in enumerate(records, 1):
            ck = run / f"step-{epoch*25:04}.pt"
            candidate, info = read_state(ck)
            validate(candidate, model, opt, src, False, cpu_review=cpu)
            require(r["ids"] == src.ids["val"] and epoch == r["epoch"] and epoch*25 == r["step"]
                    and len(r["predictions"]) == 50, "Candidate roster")
            values = [p["logit"] for p in r["predictions"]]
            loss = math.fsum(bce(x, src.labels[k]) for k,x in zip(r["ids"], values, strict=True))/50
            candidates.append(dict(epoch=epoch, bce=loss, logits=values, ids=r["ids"]))
            require(candidates == candidate["history"] and candidate["step"] == epoch*25, "Candidate history")
        require(choose(candidates) == state["history"][-1], "Wrong checkpoint selection")
    return model.eval(), marker


def hash_array(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


@contextmanager
def measure_reads():
    """Count completed library calls in this isolated, single-threaded benchmark."""
    calls = Counter()
    original_init, original_read, original_open = ZipFile.__init__, ZipFile.read, Image.open

    def opened(archive, *args, **kwargs):
        original_init(archive, *args, **kwargs)
        calls["zip_opens"] += 1

    def member(archive, *args, **kwargs):
        data = original_read(archive, *args, **kwargs)
        calls["member_reads"] += 1
        calls["logical_bytes"] += len(data)
        return data

    def png(*args, **kwargs):
        image = original_open(*args, **kwargs)
        calls["decodes"] += 1
        return image

    try:
        ZipFile.__init__, ZipFile.read, Image.open = opened, member, png
        yield calls
    finally:
        ZipFile.__init__, ZipFile.read, Image.open = original_init, original_read, original_open


def inference_only(folder, device):
    """This subprocess receives only anonymous RGB buffers and a tensor-only state dict."""
    if device == DEVICE:
        initialize()
    torch.set_num_threads(2)
    opened = []
    hooks = []
    def trace(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            p = os.fsdecode(args[0])
            opened.append(p)
            if Path(p).name in {"inputs.jsonl", "labels.jsonl", "placements.json", "optics.jsonl",
                                 "result.json", "captures.jsonl", "eval.jsonl", "test-reservation.json"}:
                raise RuntimeError("Privileged file access")
    sys.addaudithook(trace)
    state = torch.load(folder/"weights.pt", map_location="cpu", weights_only=True)
    model = Decision({k: state[k].flatten().tolist() for k in ("mean","processor_std")})
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    def capture(module, args):
        hooks.append([dict(dtype=str(t.dtype), shape=list(t.shape), digest=hash_array(t.cpu().numpy()))
                      for t in args])
    model.register_forward_pre_hook(capture)
    arrays = np.load(folder/"rgb.npy", allow_pickle=False)
    require(arrays.shape == (50,2,256,256,3) and arrays.dtype == np.uint8, "Invalid input shape")
    for c in MASKS:
        for i in range(0, len(arrays), BATCH):
            pairs = [(a, np.ones(2, dtype=bool)) for a in arrays[i:i+BATCH]]
            pixels, mask = tensors(pairs, c, device)
            before = len(hooks)
            scores = model.predict(pixels, mask)
            require(len(hooks)-before == int(c != "00"), "Unexpected forward")
            for j, result in enumerate(scores):
                log(folder/"scores.jsonl", index=i+j, condition=c, **result)
    write_json(folder/"trace.json", dict(opened=opened.copy(), forward=hooks))


def val_predictions(src, args, model, marker, device):
    ids = src.ids["val"]
    out = args.out
    expected = [(key, c) for c in MASKS for key in ids]
    require(len(expected) == 200, "Val roster size")
    roster = [dict(assignment=key, condition=c, attempt=1, retry_of=None,
                   decision_id=f"{out.name}-{key}-{c}", checkpoint=marker["sha256"],
                   mask=list(MASKS[c]), threshold=.5, status="NOT_RUN", reason="awaiting inference")
              for key,c in expected]
    write_json(out/"roster.json", roster)
    write_json(out/"not_run.json", {"B-3a": "no independent duplicate capture",
                                    "B-3b": "no independent duplicate capture", "B-4": "alias of B-0 (11)"})
    data = np.stack([src.sample(k)[0] for k in ids])
    model.cpu()
    if device == DEVICE:
        torch.cuda.empty_cache()
    command = [sys.executable, "-B", "-u", "-m", "sim.g4_eval", "blind"]
    # Reverse *within* fixed batches and use a different path. No target information is exported.
    order = [j for i in range(0, 50, BATCH) for j in reversed(range(i, min(i+BATCH, 50)))]
    predictions = []
    for name, permutation in (("blind", list(range(50))), ("renamed view", order)):
        folder = out/name
        folder.mkdir()
        torch.save(model.state_dict(), folder/"weights.pt")
        np.save(folder/"rgb.npy", data[permutation], allow_pickle=False)
        child(out, name, command+[folder, device])
        raw = ledger(folder, "scores")
        require([(r["condition"],r["index"]) for r in raw] == [(c,i) for c in MASKS for i in range(50)],
                "Anonymous results roster mismatch")
        for c, start in zip(MASKS, range(0, 200, 50), strict=True):
            for i in range(50):
                result = raw[start+i].copy()
                j = start + permutation[result.pop("index")]
                entry = dict(roster[j])
                entry.update(result)
                entry["reason"] = {"11": None, "10":"face 2 withheld", "01":"face 1 withheld",
                                   "00":"both withheld"}[c]
                if name == "blind":
                    predictions.append(entry)
                    log(out/"predictions.jsonl", **entry)
                else:
                    require(predictions[j] == entry, "Reordering changed model output")
    validate_predictions(predictions, expected)
    return predictions


def benchmark(root, out, checkpoint, device, fast):
    out.mkdir()
    t0 = time.perf_counter()
    if device == DEVICE:
        initialize()
    torch.set_num_threads(2)
    clock = sync if device == DEVICE else time.perf_counter
    process = psutil.Process()
    with Sources(root, role="independent-benchmark") as src:
        model, marker = selected(checkpoint, src, cpu=device != DEVICE)
        model.to(device)
        init = clock()-t0
        timings = []
        for repeat in (0, 1):
            if device == DEVICE:
                torch.cuda.reset_peak_memory_stats()
            start_counts = src.counts.copy()
            start_rss = process.memory_info().rss
            all_rows = []
            load_time = 0.
            split_metrics = {}
            measured = Counter()
            start = clock()
            for split, keys in src.ids.items():
                decoded = {}
                for i in range(0, len(keys), BATCH):
                    before = clock()
                    with measure_reads() as observed:
                        for k in keys[i:i+BATCH]:
                            decoded[k] = src.sample(k, fast)
                    measured.update(observed)
                    load_time += clock()-before
                for c in MASKS:
                    scored = []
                    for i in range(0, len(keys), BATCH):
                        batch_keys = keys[i:i+BATCH]
                        pixels, mask = tensors([decoded[k] for k in batch_keys], c, device)
                        result = model.predict(pixels, mask)
                        for j, (key, r) in enumerate(zip(batch_keys, result, strict=True)):
                            array, available = decoded[key]
                            valid = pixels[j][mask[j]]
                            normalized = model.normalize(valid).cpu().numpy() if len(valid) else None
                            row = dict(assignment=key, split=split, condition=c, mask=mask[j].tolist(),
                                       file_mask=available.tolist(), rgb=hash_array(array),
                                       tensor=hash_array(normalized) if normalized is not None else None, **r)
                            all_rows.append(row)
                            scored.append(row)
                    validate_predictions(scored, [(k,c) for k in keys])
                del decoded
            elapsed = clock()-start
            for split, keys in src.ids.items():
                rows = [r for r in all_rows if r["split"] == split]
                split_metrics[split] = metrics(rows, physical(src,keys), keys)[0]
            counts = src.counts - start_counts
            require(all(measured[k] == counts[k] for k in
                        ("member_reads", "zip_opens", "logical_bytes", "decodes")), "I/O trace differs")
            memory = process.memory_info()
            timing = dict(repeat=repeat, mode="optimized" if fast else "reference", pid=os.getpid(),
                          init_s=init, verify_s=src.verify_seconds, verified_bytes=src.counts["verification_bytes"],
                          wall_s=elapsed, load_s=load_time, io=dict(counts), observed=dict(measured),
                          start_rss=start_rss,
                          rss=memory.rss, peak_rss=memory.peak_wset,
                          vram=torch.cuda.max_memory_allocated() if device == DEVICE else None,
                          checkpoint=marker["sha256"], device=device)
            timings.append(timing)
            write_json(out/f"results{repeat}.json", dict(rows=all_rows, metrics=split_metrics))
            print(json.dumps(timing),flush=True)
        write_json(out/"timings.json", timings)


def compare(src, args, device):
    reference = None
    timings = []
    differences = []
    for i, fast in enumerate((False, True, True, False)):
        folder = args.out/f"process{i}"
        child(args.out, f"process{i}", [sys.executable, "-B", "-u", "-m", "sim.g4_eval", "benchmark",
                                         src.root, folder, args.checkpoint, device, str(int(fast))])
        times = read_json(folder/"timings.json")
        timings.append(times)
        for repeat in (0,1):
            data = read_json(folder/f"results{repeat}.json")
            if reference is None:
                reference = data
            require(len(data["rows"]) == 1000, "Missing benchmark row")
            for left, right in zip(reference["rows"], data["rows"], strict=True):
                if left != right:
                    differences.append(dict(process=i, repeat=repeat, left=left, right=right))
            if reference["metrics"] != data["metrics"]:
                differences.append(dict(process=i, repeat=repeat, fields="metrics"))
    write_json(args.out/"differences.json", differences)
    require(not differences, "Benchmark mismatch")
    with (args.out/"equivalence.jsonl").open("x", encoding="utf8") as output:
        for r in reference["rows"]:
            output.write(json.dumps(dict(**r, comparisons=7, max_error=0))+"\n")
    deltas = []
    for ri, fi in ((0,1),(3,2)):
        for r, f in zip(timings[ri], timings[fi], strict=True):
            rb = r["io"]["logical_bytes"]
            fb = f["io"].get("logical_bytes",0)
            require(rb > 0 and fb == (rb//2 if not r["repeat"] else 0), "Unexpected member read volume")
            deltas.append(dict(order=[ri,fi], repeat=r["repeat"], saved_bytes=rb-fb,
                               wall_saved_s=r["wall_s"]-f["wall_s"], wall_ratio=r["wall_s"]/f["wall_s"],
                               load_saved_s=r["load_s"]-f["load_s"], load_ratio=r["load_s"]/f["load_s"],
                               rss_delta=f["rss"]-r["rss"]))
    write_json(args.out/"io.json", dict(timings=timings, deltas=deltas, physical_disk_bytes=None,
                                       note="Logical ZIP bytes only. OS cache uncontrolled. Init excluded."))


def evaluate(src, args):
    device = "cpu" if args.role == "reviewer" else DEVICE
    if args.command == "compare":
        compare(src, args, device)
        return
    if device == DEVICE:
        initialize()
    t = time.perf_counter()
    model, marker = selected(args.checkpoint, src, cpu=device == "cpu", full=True)
    print(json.dumps(dict(kst=stamp(), reload_and_candidates_s=time.perf_counter()-t)), flush=True)
    try:
        rows = val_predictions(src, args, model, marker, device)
    except Exception as exc:
        log(args.out/"failures.jsonl", kst=stamp(), status="ERROR", reason=str(exc),
            remaining="NOT_RUN", attempt=1)
        raise
    write_json(args.out/"inference.json",dict(sha256=marker["sha256"], device=device,
                                              predictions=digest(args.out/"predictions.jsonl")))
    if device == DEVICE:
        recorded = ledger(args.checkpoint.parent, "validation")[marker["step"]//25-1]["predictions"]
        require(all(all(actual[k] == v for k,v in saved.items())
                    for actual,saved in zip(rows[:50],recorded,strict=True)), "Selected logits did not replay")
    ids = src.ids["val"]
    truth = physical(src, ids)
    report, joined = metrics(rows, truth, ids)
    write_json(args.out/"physical.json", truth)
    write_json(args.out/"metrics.json", report)
    for row in joined:
        log(args.out/"evaluation.jsonl", **row)
    errors = [r for r in joined if r["correct"] is False]
    write_json(args.out/"errors.json", errors)
    counter = {key: {**item, "variant": 0 if item["variant"] else 1} for key,item in truth.items()}
    flipped, _ = metrics(rows, counter, ids)
    require(report["11"]["all"] != flipped["11"]["all"], "Flipped targets did not affect evaluation")
    write_json(args.out/"TEST_ONLY_flipped.json",flipped)
    print(json.dumps({c:r["all"] for c,r in report.items()}),flush=True)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "benchmark":
        benchmark(Path(args[0]), Path(args[1]), Path(args[2]), args[3], bool(int(args[4])))
    elif mode == "blind":
        inference_only(Path(args[0]),args[1])
    else:
        raise ValueError("Invalid evaluation child mode")
