import json, hashlib, io, zipfile
from pathlib import Path
import numpy as np
import mujoco as mj
from PIL import Image
from sim.g3_raw import require
from sim.g3_split import digest,write_json
from sim.g3_placement import MODELS,PADS
from sim.g5_rollout import physical,save_frames
from sim.env import Environment

def restore(row,out):
    h=row['handoff']
    env=Environment('configs/g1.json',out,variant=row['variant'],seed=row['seed'])
    m,d=env.m,env.d
    buf=np.empty(mj.mj_sizeModel(m),dtype=np.uint8)
    mj.mj_saveModel(m,None,buf)
    require(hashlib.sha256(buf).hexdigest()==MODELS[row['variant']] and mj.__version__=="3.3.7","Physical model")
    mj.mj_resetData(m,d)
    for k in ('qpos','qvel','act','ctrl'):
        getattr(d,k)[:]=h[k]
    d.time=h['time']
    env.tick=h['step']
    mj.mj_forward(m,d)
    p=physical(env,None,None)
    sig=mj.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mj.mj_stateSize(m,sig))
    mj.mj_getState(m,d,state,sig)
    support=[0.,0.]
    for a,b,f in p['contacts']:
        if a in PADS or b in PADS:
            support[PADS[a if a in PADS else b]]+=f
    require(min(support)>0 and all(np.array_equal(getattr(d,k),h[k]) for k in ('qpos','qvel','act','ctrl','time'))
            and np.isfinite(state).all() and not d.warning.number.any()
            and (d.qpos[:6]>=m.jnt_range[:6,0]).all() and (d.qpos[:6]<=m.jnt_range[:6,1]).all(),'invalid restore')
    np.testing.assert_allclose(p['pads'],h['pad'],atol=1e-10,rtol=0)
    require(abs(row['gap']-p['gap'])<=1e-10,'gap')
    return env,dict(state=state.tolist(),support=support,gap=p['gap'])

def prepare(root,out):
    g2=Path('workflow/evidence/G2/revisions/R3/impl/G2-R3-B/r3b01')
    manifests=[]
    for stage,sha in [('G2','70b297bec32a5d54e55833a31b5fae503820b6b34eecc3a11485e969a95a7bde'),('G3',json.loads(Path('configs/g4.json').read_bytes())['manifest_sha256'])]:
        p=Path('workflow/evidence')/stage/'manifest.json'
        require(digest(p)==sha,'manifest')
        manifests.append({x['path']:x['sha256'] for x in json.loads(p.read_bytes())})
    files={}
    def check(p):
        k=('artifacts/G3/run02/'+p.relative_to(root).as_posix()) if p.is_relative_to(root) else p.as_posix()
        expected=manifests[int(p.is_relative_to(root))][k]
        require(digest(p)==expected,k)
        files[k]=expected
        return p
    def rows(p):
        return list(map(json.loads,check(p).read_bytes().splitlines()))
    val=rows(root/'exports/development/C/val/links.jsonl')[::166][:12]
    paths=[[root/x['attempt']] for x in val]+[[next(g2.glob('*/'+prefix+'*')) for prefix in pair] for pair in
        [('b0b6ee69','3cbb8245'),('ab7fd4d2','315d5e9b'),('49b62185','96df9821')]]
    schedule=[]
    for i,pair in enumerate(paths):
        for j,path in enumerate(pair):
            meta=json.loads(check(path/'result.json').read_bytes())
            h,=rows(path/'handoff.jsonl')
            c,=rows(path/'command.jsonl')
            one,two=rows(path/'captures.jsonl')
            a,o=[next(x for x in rows(path/f) if x['phase']=='sort') for f in ('actions.jsonl','observations.jsonl')]
            require(meta['status']=='DONE' and meta['version']==mj.__version__ and meta['model_sha256']==MODELS[meta['variant']]
                    and meta['seed']==(330000+i if i<12 else 22001) and c['goal']==meta['goal']
                    and one['face']==1 and two['face']==2 and one['step']<two['step']==h['step']==c['step']==a['step']==o['step']
                    and a['ctrl_before']==h['ctrl'] and o['q']==h['qpos'][:6] and o['sim_time']==h['time']
                    and a['frame_id']==o['frame_id']==two['frame_id']==f"{meta['episode']}_{h['step']:05d}",str(path))
            if i<12:
                require(val[i]['episode']==meta['episode'] and two['ledger_seq']<h['ledger_seq']<c['ledger_seq']<o['ledger_seq']<a['ledger_seq'],'order')
            if j:
                require(h==row['handoff'] and meta['goal']==1,'G2 pair')
                continue
            row=dict(pair=i,variant=meta['variant'],seed=meta['seed'],handoff=h,gap=o['gap'],origin=meta['episode'])
            if i<12:
                with zipfile.ZipFile(check(path/'frames.zip')) as z:
                    ref=[np.asarray(Image.open(io.BytesIO(z.read(o[k])))) for k in ('work','inspect')]
            else:
                ref=[np.asarray(Image.open(check(path/o[k]))) for k in ('work','inspect')]
        for goal in (0,1):
            key=f'P{i:02d}G{goal}'
            env,start=restore(row,out/key)
            try:
                frames=env.images()
                separate=save_frames(out/key,frames,'render')
                delta=[int(np.count_nonzero(x!=y)) for x,y in zip(frames,ref)]
                if goal:
                    require(start==schedule[-1]['start'],'pair mismatch')
                else:
                    common=frames
                images=save_frames(out/key,common,'initial')
                if goal:
                    require(images==schedule[-1]['images'],'initial RGB')
                schedule.append(dict(**row,case=key,goal=goal,start=start,images=images,changed=delta))
                print(key,start['support'],delta,[np.count_nonzero(x!=y) for x,y in zip(frames,common)],flush=True)
            finally:
                env.close()
    write_json(out/'sources.json',files)
    write_json(out/'schedule.json',schedule)
    print(digest(out/'schedule.json'))

if __name__=='__main__':
    import sys
    prepare(*map(Path,sys.argv[1:]))
