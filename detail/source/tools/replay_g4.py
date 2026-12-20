"""Generate a static, auditable REPLAY from the actual Val images and scores."""
import argparse
from html import escape
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sim.g3_raw import ledger, require
from sim.g3_split import digest, read_json, write_json
from sim.g4_data import Sources
from sim.g4_eval import metrics, physical
from sim.g4_train import log


def frames(src, key):
    attempt = src.root / src.rows[key]["attempt"]
    result = read_json(attempt/"result.json")
    observations = {r["frame_id"]: r for r in ledger(attempt,"observations")}
    actions = {r["frame_id"]: r for r in ledger(attempt,"actions")}
    links = []
    for cap in ledger(attempt,"captures"):
        fid = cap["frame_id"]
        obs = observations[fid]
        require(cap["step"] == obs["step"] == actions[fid]["step"], "Camera/action time mismatch")
        links.append(dict(step=cap["step"], sim_time=obs["sim_time"], phase=cap["phase"],
                          frame_id=fid, action_id=actions[fid]["action_id"], capture_id=cap["capture_id"]))
    return dict(run=result["run_id"], episode=result["episode"], links=links,
                policy_mode=result["policy_mode"], classifier="G4 B", source="REPLAY")


def error_lines(reason, font, width):
    """Keep the full reason, breaking at path separators or inside long names."""
    lines = []
    for paragraph in reason.split("\n"):
        line = ""
        for char in paragraph:
            trial = line + char
            left, _, right, _ = font.getbbox(trial)
            if right - min(0, left) > width:
                cut = max(line.rfind("/"), line.rfind("\\")) + 1 or len(line)
                lines.append(line[:cut])
                line = line[cut:]
            line += char
        lines.append(line)
    return lines


def render(path, row, trace, images):
    canvas = Image.new("RGB", (1040,650), "#111923")
    draw = ImageDraw.Draw(canvas)
    def text(x,y,msg,color="#d9e6f4",size=17):
        draw.text((x,y),msg,font=ImageFont.load_default(size=size),fill=color)
    text(24,16,"REPLAY    /    EXPERT capture    /    G4 B", "#83e6d1", 24)
    text(24,56,f'{row["decision_id"]}   |   {row["status"]}   |   mask {row["condition"]}')
    if row["status"] == "ERROR":
        text(24,160,"ERROR    No frame or prediction available", "#ffa281", 24)
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 18)
            lines = error_lines(row["reason"], font, 984)
            spacing = sum(font.getmetrics()) + 6
            height = 234 + spacing * len(lines)
            if height > canvas.height:
                expanded = Image.new("RGB", (canvas.width, height), "#111923")
                expanded.paste(canvas)
                canvas = expanded
                draw = ImageDraw.Draw(canvas)
            for n, line in enumerate(lines):
                draw.text((28, 210 + n * spacing), line, fill="#d9e6f4", font=font)
        except OSError as exc:
            raise RuntimeError(f"ERROR rendering failed: {exc}. Original: {row['reason']}") from exc
    else:
        text(24,86,f'{trace["run"]}   /   {trace["episode"]}')
        for i, use in enumerate(row["mask"]):
            x = 24+510*i
            link = trace["links"][i]
            if use:
                canvas.paste(Image.fromarray(images[i]), (x,122))
                text(x+266,142,f'Face {i+1}   {link["phase"]}')
                text(x+266,171,f'Step {link["step"]}')
                text(x+266,199,f'{link["sim_time"]:.6f} s')
                for j,key in enumerate(("frame_id","action_id","capture_id")):
                    text(x,386+20*j,f'{key}: {link[key]}',size=14)
            else:
                draw.rectangle((x,122,x+255,377),outline="#53697f")
                text(x+50,236,"No observation","#9badbf")
        score = "N/A" if row["score"] is None else repr(row["score"])
        decision = "UNAVAILABLE" if row["defect"] is None else ("DEFECT" if row["defect"] else "NORMAL")
        text(24,458,f'B    {decision}    |    score {score}    |    threshold 0.5', "#fbc984", 22)
        text(24,498,"checkpoint SHA-256    "+row["checkpoint"],size=15)
        draw.line((24,538,1016,538),fill="#466078")
        verdict = "N/A" if row["correct"] is None else ("correct" if row["correct"] else "error")
        text(24,562,f'EVALUATION ONLY    /    D{row["variant"]}    /    {row["quality"]}    /    {verdict}',
             "#ffa281" if row["correct"] is False else "#91c4ff",20)
        text(24,603,"Single-view scores are diagnostic. No downstream command or completion decision.")
    canvas.save(path)
    with Image.open(path) as saved:
        for i, use in enumerate(row["mask"]):
            if use:
                x = 24+510*i
                np.testing.assert_array_equal(np.array(saved.crop((x,122,x+256,378))), images[i])


def build(src, run, out):
    require(read_json(run/"complete.json")["source"] == src.version, "Replay input version mismatch")
    predictions = ledger(run,"predictions")
    ids = src.ids["val"]
    truth = physical(src,ids)
    report, joined = metrics(predictions,truth,ids)
    require(report == read_json(run/"metrics.json") and joined == ledger(run,"evaluation")
            and truth == read_json(run/"physical.json"), "Evaluation mismatch")
    proof = read_json(run/"inference.json")
    require(proof["predictions"] == digest(run/"predictions.jsonl")
            and all(r["checkpoint"] == proof["sha256"] for r in predictions), "Prediction checkpoint mismatch")
    links, errors, index = {}, [], []
    for row in joined:
        key = row["assignment"]
        if key not in links:
            links[key] = frames(src,key)
        images, _ = src.sample(key)
        name = key+"-"+row["condition"]+".png"
        render(out/name, row, links[key], images)
        log(out/"screen.jsonl", **row, **links[key], png=name, sha256=digest(out/name))
        index.append((row,name))
        if row["correct"] is False:
            errors.append(row["decision_id"])
    write_json(out/"errors.json", errors)
    with (out/"index.html").open("x",encoding="utf8") as page:
        page.write('<!doctype html><meta charset="utf-8"><title>TelePIX G4 REPLAY</title>'
                   '<style>body{font:16px system-ui;background:#111923;color:white;margin:2rem}'
                   'a{color:#83e6d1;margin-right:1em} img{width:min(100%,1040px)}'
                   'section{margin-bottom:2em}span{color:#ffa281}</style>'
                   '<h1>G4 검증용 재생</h1><p>실제 검사 영상 50쌍 · 양면 판정과 단면 진단 · 미관측 대조</p>'
                   '<a href="screen.jsonl">프레임과 점수 원장</a><a href="errors.json">오판 목록</a>')
        for key in ids:
            page.write(f'<a href="#{key}-11">{key}</a>')
        for row,name in index:
            ident = name[:-4]
            page.write(f'<section id="{ident}"><h2>{escape(ident)}</h2>')
            for c in ("11","10","01","00"):
                page.write(f'<a href="#{row["assignment"]}-{c}">{c}</a>')
            if row["correct"] is False:
                page.write("<span>오판</span>")
            page.write(f'<p><img loading="lazy" src="{name}" alt="{ident}"></p></section>')
    print(json.dumps(dict(screens=len(index), errors=len(errors), page=str(out/"index.html"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True,type=Path)
    parser.add_argument("--run", required=True,type=Path)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    out = args.out or args.run/"replay"
    require(not out.resolve().is_relative_to(args.root.resolve()), "Read-only inputs")
    out.mkdir(parents=True)
    try:
        with Sources(args.root,role="replay") as src:
            build(src,args.run,out)
    except Exception as exc:
        failure = dict(decision_id="N/A", status="ERROR", condition="--", mask=[False,False],
                       logit=None,score=None,defect=None,reason=str(exc))
        write_json(out/"error.json",failure)
        render(out/"error.png",failure,None,None)
        raise


if __name__ == "__main__":
    main()
