"""Inspect real Sort frames and their own measurements. Never substitutes a stale frame."""
from pathlib import Path
import argparse,json
from PIL import Image,ImageFont,ImageDraw
from sim.g6_eval import verify_run,frame,lines,read_json,schedule,exact


def panel(out,name,text,images=()):
    font=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',18)
    rows=[]
    for value in text:
        line=''
        for c in value:
            if font.getlength(line+c)>1110:
                rows.append(line)
                line=''
            line+=c
        rows.append(line)
    top=280 if images else 12
    canvas=Image.new('RGB',(1152,top+26*len(rows)+24),'#101721')
    draw=ImageDraw.Draw(canvas)
    for i,img in enumerate(images):
        canvas.paste(Image.fromarray(img),(16+288*i,12))
    for i,line in enumerate(rows):
        draw.text((16,top+26*i),line,font=font,fill='#e6f0fc' if images else '#ffb489')
    canvas.save(out/(name+'.png'))


def rounded(x):
    return ' '.join(f'{v:.5f}' for v in x)


def render(run,out,rows):
    plan=read_json(run/'plan.json')
    _,_,_,history=verify_run(run,rows,plan['checkpoint'])
    out.mkdir()
    for row in rows:
        for f in run.glob(row['case']+'_*'):
            try:
                score=next(x for x in history[row['case']] if x['attempt']==f.name)
                if score['status']=='INTERRUPTED':
                    panel(out,f.name+'_interrupted',['ACT REPLAY INTERRUPTED   current frame/action=null',str(f),
                          f"last recorded step {score['step']}    time {score['sim_time']}    recorded ticks {score['ticks']}",
                          'unrecorded ticks possible '+str(score['unrecorded_possible'])])
                    continue
                exact(score,read_json(f/'score.json'),'uncommitted')
                if score['status']=='BLOCKED':
                    panel(out,f.name+'_blocked',['ACT   REPLAY   BLOCKED    no valid pair comparison',str(f),
                        score['reason'],score['terminal']+'   ticks '+str(score['ticks'])])
                    continue
                if score['status']=='SYSTEM_ERROR':
                    err=(lines(f,'startup') or lines(f,'error'))[0]
                    panel(out,f.name+'_error',[
                        'ACT   REPLAY   DISCONNECTED    current frame/action=null    B NOT_CALLED',
                        str(f),err['position']+'   '+err['exception']+'    '+err['message'],
                        'worker    '+err.get('python','n/a'), 'model    '+err.get('model','n/a'),
                        'checkpoint  '+str(err['checkpoint']),
                        f"last recorded step {err['step']}   time {err['sim_time']}     executed ticks {score['ticks']}"])
                    print(f,err['message'])
                    continue
                cycles=lines(f,'cycles')
                indices={0,len(cycles)-1}
                if score['opened']:
                    indices.add((score['opened']-row['handoff']['step']-1)//25)
                for i in sorted(indices):
                    c=cycles[i]
                    images=frame(f,c['images'],c['frame_id'])
                    event=read_json(f/'end.json')
                    panel(out,f.name+f'_{i:03}',[
                      'ACT   REPLAY   RECORDED   work / inspect    B NOT_CALLED    capture_id=null   decision_id=null',
                      f"Run {c['run']}   {f.name}   seed {c['seed']}   goal {c['goal']}",
                      'checkpoint SHA256 '+c['checkpoint'],
                      f"step {c['step']}  relative {i*25}  time {c['sim_time']:.3f} s   frame/action {c['frame_id']}",
                      f"q / gap     {rounded(c['q'])}  /  {c['gap']:.6f} m",
                      f"ACT          {rounded(c['target'])}   chunk {c['chunk']} + {c['offset']}",
                      'ctrl         '+rounded(c['ctrl'])+'    applied '+str(c['applied']),
                      'after       '+(rounded(c['after_q']) if c['applied'] else 'NOT_APPLIED'),
                      f"post evaluation    open step {score['opened']}   final {event['status']} @ {event['step']}   occupied {score['occupied']}",
                      f"success {score['success']}    stable {score['stable']} / 250    failure {score['failure']}    {event['reason']}"],images)
            except Exception as exc:
                panel(out,f.name+'_error',['ACT   REPLAY   ERROR   DISCONNECTED    frame_id=null    action_id=null',
                    'step=null    sim_time=null    checkpoint=null    B NOT_CALLED',str(f),str(exc)])
                print('ERROR',f,repr(exc),flush=True)
                if not (f/'startup.jsonl').exists() and not (f/'error.jsonl').exists():
                    raise


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('run','schedule','out'):
        p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args()
    render(a.run,a.out,schedule(a.schedule))
