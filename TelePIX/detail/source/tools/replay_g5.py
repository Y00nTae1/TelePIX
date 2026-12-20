"""Render ACT-Scan records at their original simulation steps. Never interpolate."""
import argparse
import json
from pathlib import Path
import textwrap
from PIL import Image, ImageDraw, ImageFont

from sim.g3_raw import require
from sim.g3_split import digest, read_json, write_json


def font(size):
    return ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", size)


def screen(folder, target, item=None, error=None, capture=None):
    im=Image.new("RGB",(1140,788),"#0d1821")
    draw=ImageDraw.Draw(im)
    def put(y,text,color="#e1eef0",size=18,x=28):
        draw.text((x,y),str(text),font=font(size),fill=color)
    put(14,"REPLAY    /    ACT-Scan    /    G5", "#6adfc1", 23)
    if error is not None:
        put(86,"ERROR    ·    No image or command available","#ff9773",23)
        y=138
        for part in textwrap.wrap(str(error),width=54):
            put(y,part)
            y+=30
    else:
        r=item
        image_set=capture or r
        for i,k in enumerate(("work","inspect")):
            info=image_set["images"][k]
            p=folder/info["path"]
            require(p.parent==folder and p.name==image_set["frame_id"]+"_"+k+".png"
                    and digest(p)==info["sha256"],"Invalid RGB reference")
            with Image.open(p) as src:
                require(src.mode=="RGB" and src.size==(256,256),"Invalid image")
                im.paste(src,(28+284*i,106))
            put(68,k.upper(), "#92b7d2", 17, 28+284*i)
        put(68,f'{r["attempt"]}     seed {r["seed"]}     {r["status"]}',"#ffbf86",19,592)
        put(110,f'phase   {r["phase"]}     →     {r.get("event",{}).get("next_phase","-")}',x=592)
        step=capture["step"] if capture else r["step"]
        t=capture["time"] if capture else r["sim_time"]
        put(148,f'step    {step}      sim_time  {t:.3f} s',x=592)
        put(186,f'chunk   {r["chunk"]}   offset  {r["offset"]}     applied  {r["applied"]}/25',x=592)
        put(224,f'gap     {(r["after_q"][6] if capture else r["gap"])*1000:.2f} mm',x=592)
        put(262,'B / Sort   NOT_IMPLEMENTED',x=592)
        put(300,'decision_id   null',x=592)
        put(338,r.get("reason") or "", "#ff9773",18,592)
        def vector(label,key,y):
            put(y,label+"    "+"    ".join(f"{v:+.6f}" for v in key),size=17)
        vector("q [rad]         ", r["after_q"][:6] if capture else r["q"],390)
        vector("target + closure",r["target"],426)
        vector("ctrl before      ",r["ctrl"],462)
        vector("ctrl after        ",r["after_ctrl"],498) if "after_ctrl" in r else put(498,"No command applied")
        put(542,"frame      "+image_set["frame_id"],size=16)
        put(575,"action     "+str(r["action_id"]),size=16)
        put(608,"capture   "+str(capture["capture_id"] if capture else r.get("capture_id")),size=16)
        put(641,"run          "+r["run"]+"     episode   "+r["episode"],size=16)
        put(680,"checkpoint SHA256     "+r["checkpoint"],"#92b7d2",16)
        put(728,"Captured at end of period" if capture else "Observation before command", "#6adfc1",17)
    with target.open("xb") as f:
        im.save(f,format="PNG")


def replay(run,out):
    out.mkdir()
    schedule=read_json(run/"initial.json")
    index=[]
    for record in schedule:
        folder=run/record["attempt"]
        end=read_json(folder/"end.json")
        def data(name):
            p=folder/(name+".jsonl")
            return [json.loads(line) for line in p.read_bytes().splitlines()] if p.exists() else []
        cycles=data("cycles")
        captures={c["capture_id"]:c for c in data("captures")}
        for i,r in enumerate(cycles):
            if i not in (0,len(cycles)-1) and r.get("event",{}).get("next_phase")==r["phase"]:
                continue
            require(r["step"]==i*25 and r["episode"]==end["episode"] and r["policy_mode"]=="ACT"
                    and r["checkpoint"]==end["checkpoint"] and r["decision_id"] is None, "Broken replay link")
            for c in ([None,captures[r["capture_id"]]] if r.get("capture_id") else [None]):
                image=out/(folder.name+"_"+(c or r)["frame_id"]+".png")
                try:
                    screen(folder,image,r,capture=c)
                except Exception as exc:
                    screen(folder,out/"error.png",error=exc)
                    raise
                index.append(dict(image=image.name,source="REPLAY",attempt=folder.name,
                                  frame=(c or r)["frame_id"],step=(c or r)["step"],cycle=i,
                                  phase=r["phase"],sha256=digest(image)))
        if end["status"]=="SYSTEM_ERROR" or not cycles:
            image=out/(folder.name+"_error.png")
            screen(folder,image,error=end["reason"] or end["status"])
            index.append(dict(image=image.name,attempt=folder.name,source="REPLAY",status="ERROR"))
    write_json(out/"index.json",index)
    print(json.dumps(dict(screens=len(index),assignments=len(schedule))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    replay(args.run,args.out)

