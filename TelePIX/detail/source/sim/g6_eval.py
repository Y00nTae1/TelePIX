"""Sort evaluation, isolated from the control loop."""
from pathlib import Path
import hashlib, json, math, os, uuid
import numpy as np
from PIL import Image
from sim.g3_placement import FLOORS,PADS,geometry,valid
from sim.g3_raw import require, handoff_gap
from sim.g3_split import digest
from sim.g6_rollout import advance,condition,encode,checked,native,schedule,ROOT,PROTOCOL,model_id,atomic,inverse

BINS=((.5,.32),(.5,-.32))


def relative(p):
    R=np.reshape(p['flange'],(3,3))
    return R.T@(np.array(p['qpos'][-7:-4])-p['pads']),R.T@np.reshape(p['part'],(3,3))


def placement(ticks,initial,goal,variant):
    offset,basis=relative(initial)
    opened=release=collision=drop=None
    stable=lost=maxloss=0
    maxslide=maxturn=0.
    occupied=[False,False]
    last={}
    parts=range(67,77 if variant else 78)
    for p in ticks:
        t=p['tick']
        support=[0.,0.]
        floors=[False,False]
        for a,b,f in p['contacts']:
            other=a if b in parts else b if a in parts else None
            if other in PADS:
                support[PADS[other]]+=f
            elif other in FLOORS:
                floors[FLOORS.index(other)]=True
            if other not in PADS and other!=FLOORS[goal] and not collision:
                collision=dict(step=t,geoms=[a,b],force=f)
        last=geometry(p['qpos'],p['qvel'],BINS[goal],floors[goal],support)
        if not opened and p['ctrl'][6]<=255*.55125:
            opened=t
        if not opened:
            v,A=relative(p)
            slip=float(np.linalg.norm(v-offset))
            turn=math.degrees(math.acos(np.clip((np.trace(A@basis.T)-1)/2,-1,1)))
            lost=lost+1 if min(support)<=0 else 0
            maxslide,maxturn,maxloss=max(maxslide,slip),max(maxturn,turn),max(maxloss,lost)
            if not drop and (lost>=25 or slip>.005 or turn>10):
                drop=dict(tick=t,lost=lost,slip=slip,turn=turn)
        if not release and max(support)<=0:
            release=dict(step=t,center=last['center'],top=last['top'],max_xy=last['max_xy'])
            if not drop and (not opened or last['max_xy']>=.1 or last['top']>=.09):
                drop=release
        stable=stable+1 if opened and last['valid'] else 0
        occupied=[floor and geometry(p['qpos'],p['qvel'],BINS[i],floor,support)['max_xy']<.1 for i,floor in enumerate(floors)]
    return dict(opened=opened,release=release,collision=collision,drop=drop,max_loss=maxloss,
                max_slip=maxslide,max_turn=maxturn,stable=stable,shortfall=max(0,250-stable),
                missing_cycles=max(0,250-stable)/25,occupied=occupied,wrong=occupied[1-goal],last=last)


def lines(folder,name):
    path=folder/(name+'.jsonl')
    if not path.exists():
        return []
    data=path.read_bytes()
    if not data and name=='physics':
        return []
    if not data.endswith(b'\n'):
        raise ValueError(f'{name} incomplete after {data.count(bytes([10]))} full lines, unverified tail')
    def unique(items):
        obj=dict(items)
        require(len(items)==len(obj),"duplicate key")
        return obj
    rows=[json.loads(line,object_pairs_hook=unique) for line in data.splitlines()]
    require(all(type(x) is dict and x for x in rows),name)
    return rows


def frame(folder,record,fid):
    require(set(record)=={'work','inspect'},'views')
    images=[]
    for k in ('work','inspect'):
        item=record[k]
        p=folder/(fid+'_'+k+'.png')
        require(item==dict(path=p.name,sha256=digest(p)),'frame identity')
        with Image.open(p) as im:
            require(im.format=='PNG' and im.mode=='RGB','image format')
            im.verify()
        images.append(np.asarray(Image.open(p)))
    require(np.shape(images)==(2,256,256,3) and all(x.dtype==np.uint8 and x.any() for x in images),'frames')
    return images


def exact(a,b,msg):
    def dump(x):
        return json.dumps(x,sort_keys=True,allow_nan=False,default=native)
    require(dump(a)==dump(b),msg)


def inventory(folder):
    return {p.name:digest(p) for p in folder.iterdir() if p.name not in
            ('receipt.json','receipt.tmp','score.json','score.tmp','interrupted.json','interrupted.tmp') and p.suffix!='.err'}


def seal(folder):
    from sim.g6_rollout import _schedule_root
    row=next(x for x in schedule(_schedule_root/'schedule.json') if x['case']==folder.name[:5])
    result,inv=validate(folder,row,read_json(folder.parent/'plan.json'))
    require(result['status']!='INTERRUPTED','uncommitted')
    atomic(folder/'receipt.json',inv)




def read_json(path):
    def unique(pairs):
        obj=dict(pairs)
        require(len(obj)==len(pairs),'duplicate key')
        return obj
    obj=json.loads(path.read_bytes(),object_pairs_hook=unique)
    require(type(obj) is dict,'expected object')
    json.dumps(obj,allow_nan=False)
    return obj


def issued(s):
    return isinstance(s,str) and uuid.UUID(s).hex==s and uuid.UUID(s).version==4


def vectors(obj,**sizes):
    for key,n in sizes.items():
        v=obj[key]
        require(type(v) is list and len(v)==n and all(type(x) is float and math.isfinite(x) for x in v),key)


def geometry_fields(state):
    vectors(state,pads=3,flange=9,part=9,qpos=21)
    for name in ('flange','part'):
        m=np.reshape(state[name],(3,3))
        require(abs(np.linalg.det(m)-1)<1e-8 and np.max(abs(m.T@m-np.eye(3)))<1e-8,name)


def physical_tick(t,p,y,fid):
    require(set(t)==set('tick time ctrl_before ctrl bias applied qpos qvel warnings gap contacts pads flange part action_id'.split()),'tick fields')
    geometry_fields(t)
    vectors(t,ctrl_before=7,ctrl=7,bias=6,applied=6,qvel=20)
    require(type(t['tick']) is int and t['tick']==p['tick']+1 and type(t['time']) is float
            and t['time']==p['time']+.002 and t['action_id']==fid and t['ctrl_before']==p['ctrl']
            and type(t['gap']) is float and abs(t['gap']-handoff_gap(t['qpos']))<=1e-10,'physical tick')
    ctrl=np.array(p['ctrl'])
    ctrl[:6]+=np.clip(y[:6]-ctrl[:6],-.002,.002)
    ctrl[6]=y[6]*255
    require(t['ctrl']==ctrl.tolist() and t['bias']==t['applied'],'actuation')
    require(type(t['contacts']) is list and all(type(a) is int and type(b) is int and 0<=a<78 and 0<=b<78
            and a!=b and type(f) is float and math.isfinite(f) for a,b,f in t['contacts']),'contacts')
    require(len(t['warnings'])==8 and all(type(x) is int and not x for x in t['warnings']),'warnings')


def cause(err):
    import ast
    reason=err['reason']
    name=err['exception']
    msg=err['message']
    call=ast.parse(reason,mode='eval').body
    require(isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id==name and not call.keywords,'exception')
    args=tuple(ast.literal_eval(x) for x in call.args)
    detail=str(Exception(*args))
    if name=='KeyError' and len(args)==1:
        detail=repr(args[0])
    if name=='FileNotFoundError' and len(args)==5:
        detail=str(FileNotFoundError(*args))
    trace=err['traceback']
    header='Traceback (most recent call last):\n'
    import re
    tail=trace.rsplit(header,1)[-1]
    match=re.search(r'(?m)^[^ \t\n]',tail)
    require(trace.startswith(header) and tail.startswith('  File ') and match and
            tail[match.start():]==name+(': '+msg if msg else '')+'\n' and msg==detail and
            reason==name+'('+', '.join(map(repr,args))+')' and type(err['wall']) is float and err['wall']>0,'error cause')
    payload=err.copy()
    sha=payload.pop('record_sha')
    require(sha==hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest(),'error sha')
    return {k:err[k] for k in ('exception','reason','traceback','wall','record_sha','message','position')}


def snapshot(path,p):
    with np.load(path) as data:
        sizes=dict(qpos=(21,),qvel=(20,),ctrl=(7,),time=(),act=(0,),qacc_warmstart=(20,),qfrc_applied=(20,))
        require(sorted(data.files)==sorted(sizes),'snapshot keys')
        for key,size in sizes.items():
            a=data[key]
            require(a.shape==size and a.dtype==np.float64 and np.isfinite(a).all(),key)
            if key in ('qpos','qvel','ctrl','time'):
                require(np.array_equal(a,p[key]),'terminal '+key)
        require(np.array_equal(data['qfrc_applied'],np.r_[p.get('applied',[0.]*6),np.zeros(14)]),'applied')


def partial_end(raw,event,minimum):
    """A torn end write is never committed. Seconds are measured only at publication."""
    import re
    sample=json.dumps(dict(**event,seconds=0.),sort_keys=True)
    left,right=sample.split('"seconds": 0.0')
    left=(left+'"seconds": ').encode()
    if left.startswith(raw):
        return True
    if not raw.startswith(left):
        return False
    digits,sep,rest=raw[len(left):].partition(b',')
    if not sep:
        return bool(re.fullmatch(rb'(?:0|[1-9][0-9]*)(?:\.[0-9]*)?(?:e[+-]?[0-9]*)?',digits))
    value=float(digits)
    return (math.isfinite(value) and value>0 and value>=minimum and repr(value).encode()==digits
            and (right+'\n').encode().startswith(sep+rest))


def image_prefix(folder,fid,files):
    images={}
    for k in ('work','inspect'):
        path=folder/(fid+'_'+k+'.png')
        if not path.exists():
            break
        files.add(path.name)
        images[k]=dict(path=path.name,sha256=digest(path))
        if k=='work' and not (folder/(fid+'_inspect.png')).exists():
            v=np.asarray(Image.open(path))
            require(v.shape==(256,256,3) and v.dtype==np.uint8 and v.any(),'partial frame')
    return images


def validate(folder,row,plan,stream=None):
    from sim.g6_rollout import action_stats,initial_views
    case=row['case']
    goal=row['goal']
    h=row['handoff']
    expected=dict(run=plan['run'],case=case,checkpoint=plan['checkpoint'],attempt=folder.name)
    require(folder.name.startswith(case+'_') and issued(folder.name[6:]) and issued(plan['run']),'attempt')
    exact(read_json(folder/'begin.json'),expected,'begin')
    files={'begin.json','previous.json'}
    errfiles=list(folder.glob('*.err'))
    require(len(errfiles)<=1 and all(issued(x.stem) for x in errfiles),'worker log')
    end=folder/'end.json'
    tmp=folder/'end.tmp'
    terminal=end.exists()
    require(not (terminal and tmp.exists()),'end conflict')
    base=dict(**expected,goal=goal,seed=row['seed'],status='INTERRUPTED',success=False,ticks=0,
              step=None,sim_time=None,unrecorded_possible=False)
    def finish(result=None):
        if result is not None:
            if terminal:
                exact(read_json(end),result,'end')
                files.add(end.name)
                for k in ('step','sim_time','unrecorded_possible'):
                    del base[k]
                base.update(status=result['status'],reason=result['reason'])
            elif tmp.exists():
                raw=(json.dumps(result,sort_keys=True,allow_nan=False)+'\n').encode()
                require(raw.startswith(tmp.read_bytes()),'end prefix')
                files.add(tmp.name)
        inv=inventory(folder)
        require(files==set(inv),'unexpected or missing files '+str(files^set(inv)))
        return base,inv
    startup=lines(folder,'startup')
    errors=lines(folder,'error')
    require(len(startup)+len(errors)<=1,'errors')
    rendered=image_prefix(folder,'render',files)
    if not (folder/'context.json').exists():
        if errfiles:
            nonce=errfiles[0].stem
            require(plan['checkpoint'] is not None and nonce not in (plan['run'],folder.name[6:]),'worker identity')
            if stream is not None:
                require(nonce not in stream['ids'],'duplicate startup worker')
                stream['ids'].add(nonce)
        elif rendered or (folder/'restore.json').exists() or (startup and startup[0]['position']=='restore'):
            require(plan['checkpoint'] is not None and
                    (stream['nonce'] is not None if stream is not None else case!=plan['cases'][0]),
                    'missing restore worker')
    if len(rendered)==2:
        raw=frame(folder,rendered,'render')
    if startup:
        files.add('startup.jsonl')
        err=startup[0]
        position=err['position']
        ready=err['step'] is not None
        require(position in ('startup','restore') and (position=='restore' or not (ready or rendered))
                and (ready or not rendered) and all(type(err[k]) is str and err[k] for k in ('python','model')),'startup')
        require(plan['checkpoint'] is not None or (position=='startup' and not errfiles and err['exception']=='FileNotFoundError'
                and err['message']==err['model']),'missing checkpoint')
        if position=='startup' and plan['checkpoint'] is not None:
            require(errfiles,'worker startup')
        if ready:
            require(position=='restore','restore time')
        if 'client=Client(' in err['traceback'] or 'raise FileNotFoundError(str(args.checkpoint))' in err['traceback']:
            require(position=='startup','startup traceback')
        if 'env,state=restore(' in err['traceback']:
            require(position=='restore' and not ready,'restore traceback')
        exact(err,dict(**expected,**cause(err),applied=0,python=err['python'],model=err['model'],
              step=h['step'] if ready else None,sim_time=h['time'] if ready else None),'startup record')
        base.update(step=err['step'],sim_time=err['sim_time'])
        return finish(dict(**expected,status='SYSTEM_ERROR',reason=err['reason'],step=err['step']))
    if not (folder/'restore.json').exists():
        require(not (rendered or errfiles) or plan['checkpoint'] is not None,'restore without model')
        return finish()
    require(plan['checkpoint'] is not None and len(rendered)==2,'restore')
    files.add('restore.json')
    restored=read_json(folder/'restore.json')
    initial=restored['initial']
    geometry_fields(initial)
    require(set(initial)=={'qpos','flange','part','pads'} and initial['qpos']==h['qpos']
            and np.max(abs(np.subtract(initial['pads'],h['pad'])))<=1e-10,'initial')
    first=initial_views(row)
    diff=[int(np.count_nonzero(x!=y)) for x,y in zip(raw,first)]
    reverse=restored['differences']!=diff
    if reverse:
        diff=[int(np.count_nonzero(x!=y)) for x,y in zip(raw,first[::-1])]
    exact(restored,dict(state=row['start'],initial=initial,images=rendered,differences=diff),'restore')
    base.update(step=h['step'],sim_time=h['time'])
    if not (folder/'context.json').exists():
        return finish()
    files.add('context.json')
    ctx=read_json(folder/'context.json')
    handshake=ctx['handshake']
    nonce=handshake['nonce']
    require(issued(ctx['episode']) and issued(ctx['token']) and issued(nonce) and
            len({ctx['episode'],ctx['token'],nonce,folder.name[6:],plan['run']})==5 and
            (not errfiles or nonce==errfiles[0].stem),'episode')
    stats=action_stats(handshake)
    exact(handshake,dict(action_stats=stats.tolist(),protocol=PROTOCOL,nonce=nonce,sha=plan['checkpoint'],
                         config=digest(ROOT/'configs/g6.json')),'handshake')
    common=dict(**expected,goal=goal,seed=row['seed'],episode=ctx['episode'],policy_mode='ACT',source='REPLAY',decision_id=None,B='NOT_CALLED')
    limits=np.array([6.2832,6.2832,2.7925,6.2832,6.2832,6.2832])
    exact(ctx,dict(**common,token=ctx['token'],assignment=row,handshake=handshake,initial=h['qpos'],
                   joint_limits=np.stack((-limits,limits),axis=1)),'context')
    if stream is None:
        require(errfiles or case!=plan['cases'][0],'missing first worker')
    else:
        if stream['nonce']==nonce:
            require(not errfiles,'duplicate worker creation')
        else:
            require(errfiles,'missing worker creation')
        for key in ('episode','token'):
            require(ctx[key] not in stream['ids'],'reused identity')
            stream['ids'].add(ctx[key])
        if stream['nonce']!=nonce:
            require(nonce not in stream['ids'],'reused worker')
            stream['ids'].add(nonce)
            stream.update(nonce=nonce,seq=0)
    chunks,cycles,requests,ticks=[lines(folder,k) for k in ('chunks','cycles','requests','physics')]
    for label,records in [('requests',requests),('cycles',cycles),('physics',ticks),('chunks',chunks),('error',errors)]:
        if records:
            files.add(label+'.jsonl')
    if (folder/'physics.jsonl').exists() and not ticks:
        require(len(requests)>len(cycles),'empty physics')
        files.add('physics.jsonl')
    p=dict(**h,tick=h['step'],gap=row['gap'])
    invalid=False
    stable=consumed=used=sent=i=0
    result='RUNNING'
    latest=None
    reason=None
    while result=='RUNNING':
        fid=f"{ctx['episode']}_{p['tick']}"
        images=image_prefix(folder,fid,files)
        stages={'observe':(latest,(-i)%4)} if not images else {}
        before=dict(**common,frame_id=fid,step=p['tick'],sim_time=p['time'],phase='sort',q=p['qpos'][:6],
                    gap=p['gap'],ctrl=p['ctrl'],qvel=p['qvel'][:6],capture_id=None,action_id=None,chunk=None)
        stages['images']=(before.copy(),(-i)%4)
        if len(images)<2:
            if i==0 and images:
                require(images['work']['sha256']==row['images']['inspect' if reverse else 'work']['sha256'],'partial initial image')
            break
        views=frame(folder,images,fid)
        if i==0:
            seen=[images[k]['sha256'] for k in ('work','inspect')]
            wanted=[row['images'][k]['sha256'] for k in ('work','inspect')]
            require(seen==wanted or seen==wanted[::-1],'common first frame')
            invalid=seen!=wanted
            require(not reverse or invalid,'render differences')
            if invalid and chunks:
                require(plan['run']=='ce315db3ff9f4d29be2a5e9c7928c7f6' and case=='P00G0','first image mismatch')
        before.update(images=images)
        stages['query']=(before.copy(),(-i)%4)
        if invalid and i==0:
            stages['images']=(before.copy(),0)
        if i%4==0:
            if used==len(chunks):
                break
            chunk=chunks[used]
            used+=1
            seq=chunk['chunk']
            require(type(seq) is int and seq>0 and (seq==chunks[0]['chunk']+i//4)
                    and (not errfiles or seq==used),'sequence')
            if stream is not None:
                stream['seq']+=1
                require(stream['seq']==seq,'worker sequence')
            body=encode(views,condition(p['qpos'][:6]+[p['gap']],goal))
            header=dict(nonce=nonce,episode=ctx['token'],seq=seq,step=p['tick'],reset=i==0,hash=hashlib.sha256(body).hexdigest())
            checked(({k:chunk[k] for k in ('request','actions','prediction')},b''),header)
            inverse(chunk,handshake)
            require(type(chunk['seconds']) is float and 0<=chunk['seconds']<=10,'chunk time')
            exact(chunk,dict(request=header,chunk=seq,frame_id=fid,seconds=chunk['seconds'],
                  prediction=np.array(chunk['prediction'],float),actions=np.array(chunk['actions'],float)),'chunk')
            stages={}
        y=np.array(chunk['actions'][0][i%4])
        before.update(action_id=fid,chunk=seq,offset=i%4,target=y,saturated=np.abs(y[:6]-p['ctrl'][:6])>.002)
        if not (0<=y[6]<=1 and (abs(y[:6])<=limits).all()):
            if i==len(cycles):
                break
            result='PHYSICAL_FAIL'
            reason='OUT_OF_RANGE'
            exact(cycles[i],dict(**before,applied=0,discarded=3-i%4,status=result,reason=reason),'range')
            i+=1
            break
        stages['request']=(before.copy(),3-i%4)
        if sent==len(requests):
            break
        exact(requests[sent],before,'request')
        sent+=1
        count=min(25,len(ticks)-consumed)
        for t in ticks[consumed:consumed+count]:
            physical_tick(t,p,y,fid)
            if not (errors and t is ticks[-1] and errors[0]['position']=='apply'):
                require((np.abs(t['qpos'][:6])<=limits).all(),'joint safety')
            p=t
        consumed+=count
        latest=dict(**before,applied=count,after_step=p['tick'],after_time=p['time'],
                    after_q=p['qpos'][:6]+[p['gap']],after_ctrl=p['ctrl'])
        stages={'apply':(latest.copy(),3-i%4)}
        if count<25:
            break
        vel=float(np.max(np.abs(p['qvel'][:6])))
        err=float(np.max(np.abs(p['qpos'][:6]-y[:6])))
        stable,state=advance(stable,vel,err,p['gap'],i+1)
        stages['transition']=(latest.copy(),3-i%4)
        latest.update(velocity=vel,error=err,stable=stable,status=state,discarded=3-i%4 if state!='RUNNING' else 0)
        stages['cycle']=(latest,3-i%4)
        if i==len(cycles):
            break
        exact(cycles[i],latest,'cycle')
        i+=1
        result=state
    require((consumed,sent,used,i)==(len(ticks),len(requests),len(chunks),len(cycles)),'orphan rows')
    base.update(ticks=consumed,step=p['tick'],sim_time=p['time'],
                unrecorded_possible=bool(sent>i and consumed<sent*25 and not errors))
    if errors:
        err=errors[0]
        pos=err['position']
        require(result=='RUNNING' and pos in stages and err['status'] in ('ERROR','DISCONNECTED'),'failure boundary')
        latest,discarded=stages[pos]
        reason=err['reason']
        if err['message']=='ACT disconnected':
            require(err['status']=='DISCONNECTED' and pos in ('apply','query'),'disconnect')
        if pos in ('apply','transition','cycle'):
            require('physics.jsonl' in files,'missing physics log')
        exact(err,dict(**common,**cause(err),step=p['tick'],sim_time=p['time'],phase='sort',latest=latest,
                       error=reason,discarded=discarded,status=err['status']),'error record')
        result='SYSTEM_ERROR'
    if not (folder/'end.npz').exists():
        return finish()
    snapshot(folder/'end.npz',p)
    files.add('end.npz')
    # KeyboardInterrupt bypasses except Exception but still runs finally.
    # A matching snapshot alone never establishes a terminal transition.
    if result=='RUNNING' or not (terminal or tmp.exists()):
        return finish()
    event=dict(**common,step=p['tick'],sim_time=p['time'],status=result,reason=reason,phase='sort')
    if errors:
        event['error_sha']=errors[0]['record_sha']
    source=end if terminal else tmp
    try:
        seconds=read_json(source)['seconds']
    except json.JSONDecodeError:
        require(not terminal,'invalid end')
        raw=tmp.read_bytes()
        require(partial_end(raw,event,sum(c['seconds'] for c in chunks)),'unverified end prefix')
        files.add(tmp.name)
        return finish()
    require(type(seconds) is float and 0<seconds and seconds>=sum(c['seconds'] for c in chunks),'elapsed')
    base,inv=finish(dict(**event,seconds=seconds))
    if not terminal:
        return base,inv
    status=result

    outcomes=placement(ticks,restored['initial'],goal,row['variant'])
    success=bool(status=='SORT_ENDED' and outcomes['stable']>=250 and outcomes['release']
                 and not outcomes['collision'] and not outcomes['drop'])
    base.update(**outcomes,ticks=len(ticks),success=success,seconds=seconds,
                failure=None if success else 'F10' if status=='SYSTEM_ERROR' else 'F08' if outcomes['wrong'] else 'F09')
    if invalid:
        require(status=='TIMEOUT' and len(ticks)==9000,'initial RGB mismatch')
        base.update(status='BLOCKED',terminal=status,success=False,failure='F10',reason='INITIAL_CAMERAS_REVERSED')
    if chunks:
        base.update(prediction=chunks[0]['prediction'][0][0],target=chunks[0]['actions'][0][0])
    return base,inv


def inspect(folder,row,plan):
    base,inv=validate(folder,row,plan)
    require(base['status']!='INTERRUPTED','uncommitted end')
    exact(read_json(folder/'receipt.json'),inv,'receipt')
    return dict(**base,receipt=digest(folder/'receipt.json'))


def commit(folder,row,plan):
    score=inspect(folder,row,plan)
    atomic(folder/'score.json',score)
    return score


def stream_state():
    return dict(ids=set(),nonce=None,seq=0)


def binding(run,plan):
    require(run.resolve()==run.absolute() and issued(plan['run']),'run path')
    exact(read_json(run/'plan.json'),plan,'run binding')
    sha=plan['checkpoint']
    require(sha is None or isinstance(sha,str) and len(sha)==64 and all(c in '0123456789abcdef' for c in sha),'model id')
    require(set(plan)=={'run','schedule','checkpoint','cases'} and plan['schedule']=='c3edc55ec577ba7c3eb30c5800d9bc96ef599e2219b0d25d7b43ebadf7fb79ac'
            and plan['cases']==[f'P{i:02}G{g}' for i in range(15) for g in (0,1)],'run schedule')
    gap=False
    for case in plan['cases']:
        folders=list(run.glob(case+'_*'))
        require(not (gap and folders),'out of order cases')
        gap=not any((p/'end.json').exists() for p in folders)
    for p in run.iterdir():
        require(p.resolve()==p.absolute() and (p.is_file() and p.name in ('plan.json','closed.json','closed.tmp')
                or p.is_dir() and p.name[:5] in plan['cases'] and p.name[5:6]=='_' and issued(p.name[6:])),'unexpected run file')
    if (run/'closed.json').exists() or (run/'closed.tmp').exists():
        require(not gap,'premature close')
        check_atomic(run/'closed.json',closure(run,plan),False,allow_pending=True)


def check_atomic(path,value,repair,allow_pending=False):
    tmp=path.with_suffix('.tmp')
    raw=(json.dumps(value,sort_keys=True,allow_nan=False,default=native)+'\n').encode()
    if path.exists():
        require(not tmp.exists() and path.read_bytes()==raw,'commit conflict '+path.name)
    elif repair:
        atomic(path,value)
    else:
        require(allow_pending and tmp.is_file() and raw.startswith(tmp.read_bytes()),'missing '+path.name)


def registration(folder,plan,case):
    return dict(run=plan['run'],attempt=folder.name,case=case,checkpoint=plan['checkpoint'])


def pending(folder,begin):
    # Before begin is committed, no simulator or worker can have been created.
    names={p.name for p in folder.iterdir()}
    if names<= {'begin.tmp'}:
        raw=(json.dumps(begin,sort_keys=True)+'\n').encode()
        require(not names or raw.startswith((folder/'begin.tmp').read_bytes()),'invalid pending registration')
        return True
    if names=={'begin.json'}:
        raw=(folder/'begin.json').read_bytes()
        pretty=(json.dumps(begin,indent=2,sort_keys=True)+'\n').replace('\n',os.linesep).encode()
        if pretty.startswith(raw) and not raw.rstrip().endswith(b'}'):
            return True
    return False


def legacy_marker(folder,begin,previous):
    # R1 could seal an interruption before previous.json. The sealed digest
    # describes the prefix at that instant, not a later recovery append.
    prev=folder/'previous.json'
    tmp=prev.with_suffix('.tmp')
    marker=folder/'interrupted.json'
    raw=(json.dumps(previous,sort_keys=True)+'\n').encode()
    live=prev if prev.exists() else tmp
    data=live.read_bytes() if live.exists() else b''
    require(raw.startswith(data) and not (prev.exists() and tmp.exists()),'history prefix')
    old=read_json(marker)['evidence']
    expected={'begin.json':digest(folder/'begin.json')}
    if 'previous.tmp' in old:
        require(live.exists() and any(hashlib.sha256(data[:k]).hexdigest()==old['previous.tmp']
                                      for k in range(len(data)+1)),'legacy prefix')
        expected['previous.tmp']=old['previous.tmp']
    check_atomic(marker,dict(**begin,status='INTERRUPTED',evidence=expected),False)


def attempts(run,row,plan,repair=False,stream=None):
    case=row['case']
    pending_close=any(run.glob('closed.*'))
    repair=repair and not pending_close
    ordered=[]
    for folder in run.glob(case+'_*'):
        require(folder.is_dir() and folder.resolve()==folder.absolute() and issued(folder.name[6:]),'attempt identity')
        require(all(p.is_file() and p.resolve()==p.absolute() for p in folder.iterdir()),'attempt files')
        path=folder/'previous.json'
        refs=read_json(path) if path.exists() else None
        ordered.append((len(refs) if refs is not None else math.inf,folder,refs))
    previous={}
    done=[]
    failed=[]
    require(len(set(x[0] for x in ordered))==len(ordered),'branched history')
    for index,(_,folder,refs) in enumerate(sorted(ordered)):
        last=index==len(ordered)-1
        require(not done,'retry after terminal')
        begin=registration(folder,plan,case)
        if pending(folder,begin):
            require(last and not pending_close,'orphan registration')
            continue
        exact(read_json(folder/'begin.json'),begin,'identity')
        marker=folder/'interrupted.json'
        prev=folder/'previous.json'
        if refs is None:
            require(last and repair and {p.name for p in folder.iterdir()}<=
                    {'begin.json','previous.tmp','interrupted.json','interrupted.tmp'},'missing previous')
            if (folder/'interrupted.tmp').exists():
                require(not marker.exists(),'duplicate marker')
                raw=(json.dumps(previous,sort_keys=True)+'\n').encode()
                partial=prev.with_suffix('.tmp')
                require(not partial.exists() or raw.startswith(partial.read_bytes()),'history prefix')
                atomic(marker,dict(**begin,status='INTERRUPTED',evidence=inventory(folder)))
            if marker.exists():
                legacy_marker(folder,begin,previous)
            atomic(prev,previous)
        check_atomic(prev,previous,False)
        terminal=(folder/'end.json').exists()
        require(terminal or not any(folder.glob('receipt.*')) and not any(folder.glob('score.*')),'uncommitted terminal')
        require(not terminal or not any(folder.glob('interrupted.*')),'terminal conflict')
        if not last:
            require(marker.is_file(),'uncommitted ancestor')
        score,inv=validate(folder,row,plan,stream)
        if terminal:
            receipt=folder/'receipt.json'
            require(receipt.exists() or not any(folder.glob('score.*')),'unsealed score')
            check_atomic(receipt,inv,repair)
            score['receipt']=digest(receipt)
            check_atomic(folder/'score.json',score,repair)
            done.append(score)
        else:
            value=dict(**begin,status='INTERRUPTED',evidence=inv)
            if marker.exists() and read_json(marker)!=value:
                # R1 could issue an interruption before previous.json. Only the exact
                # pre-registration inventory and verified history are admissible.
                require(set(inv)=={'begin.json','previous.json'} and not any(folder.glob('*.err')),'invalid legacy marker')
                legacy_marker(folder,begin,previous)
            else:
                check_atomic(marker,value,repair)
            previous[folder.name]=digest(marker)
            failed.append(dict(**score,evidence=inv))
        if stream is not None and (not terminal or score['status']=='SYSTEM_ERROR'):
            stream['nonce']=None
    return done,failed


def recover(run,row,plan,stream=None):
    binding(run,plan)
    if stream is None:
        stream=stream_state()
        from sim.g6_rollout import _schedule_root
        for prior in schedule(_schedule_root/'schedule.json'):
            if prior['case']==row['case']:
                exact(prior,row,'assignment')
                break
            require(attempts(run,prior,plan,False,stream)[0],'unfinished predecessor')
    return bool(attempts(run,row,plan,True,stream)[0])


def interval(k,n):
    z=1.959963984540054
    p=k/n
    center=p+z*z/(2*n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [0 if k==0 else max(0,(center-half)/(1+z*z/n)),1 if k==n else min(1,(center+half)/(1+z*z/n))]


def pair(run,a,b):
    if a['status']=='BLOCKED' or b['status']=='BLOCKED':
        return dict(cases=[a['case'],b['case']],status='BLOCKED',successes=0)
    pa,pb=[run/x['attempt'] for x in (a,b)]
    def first(key,x,y):
        for i,(u,v) in enumerate(zip(x,y)):
            if u[key]!=v[key]:
                return dict(index=i,left=u[key],right=v[key])
        return None
    left,right=[lines(f,'physics') for f in (pa,pb)]
    x,y=[lines(f,'chunks') for f in (pa,pb)]
    def actions(chunks,k):
        return [{k:t} for c in chunks for t in c[k][0][:4]]
    return dict(cases=[a['case'],b['case']],successes=int(a['success'])+int(b['success']),
                ctrl=first('ctrl',left,right),qpos=first('qpos',left,right),
                **{k:first(k,actions(x,k),actions(y,k)) for k in ('prediction','actions')})


def closure(run,plan):
    files={}
    for case in plan['cases']:
        scores=list(run.glob(case+'_*/score.json'))
        require(len(scores)==1,'case scores')
        for file in scores+list(run.glob(case+'_*/interrupted.json')):
            files[file.parent.name]=digest(file)
    return dict(plan=digest(run/'plan.json'),files=files)


def verify_run(run,rows,checkpoint):
    plan=read_json(run/'plan.json')
    binding(run,plan)
    require(plan['cases']==[r['case'] for r in rows] and plan['checkpoint']==checkpoint,'plan')
    scores=[]
    interrupted=[]
    history={}
    stream=stream_state()
    for row in rows:
        done,failed=attempts(run,row,plan,False,stream)
        interrupted+=failed
        case=row['case']
        history[case]=failed+done
        scores.append(history[case][-1] if history[case] else
                      dict(case=case,goal=row['goal'],status='NOT_RUN',success=False,ticks=0))
    require(any(s['status'] in ('NOT_RUN','INTERRUPTED') for s in scores) or (run/'closed.json').is_file(),'unclosed run')
    return plan,scores,interrupted,history


def metrics(a):
    run=a.run
    plan,scores,interrupted,history=verify_run(run,schedule(a.schedule),model_id(a.checkpoint))
    def counts(group):
        chains=[history[s['case']] for s in group]
        all_attempts=[v for chain in chains for v in chain]
        started=sum(bool(chain) for chain in chains)
        executed=sum(any(v['ticks'] for v in chain) for chain in chains)
        uncertain=sum(bool(v.get('unrecorded_possible')) for v in all_attempts)
        return dict(started=started,executed=executed,attempts=len(all_attempts),
                    ticks_are_lower_bound=bool(uncertain),
                    execution_unknown=sum(any(v.get('unrecorded_possible') for v in c) and not any(v['ticks'] for v in c) for c in chains),
                    executed_attempts=sum(v['ticks']>0 for v in all_attempts),
                    ticks=sum(v['ticks'] for v in all_attempts),unknown_tail_attempts=uncertain,
                    not_driven=sum(v['ticks']==0 and not v.get('unrecorded_possible') for v in all_attempts),
                    interruptions=sum(v['status']=='INTERRUPTED' for v in all_attempts),
                    first_success=sum(bool(c and c[0]['success']) for c in chains))
    def summarize(group):
        pairs=[]
        for x,y in zip(group[::2],group[1::2]):
            if any(s['status'] in ('NOT_RUN','SYSTEM_ERROR','INTERRUPTED') or len(history[s['case']])>1 for s in (x,y)):
                pairs.append(None)
            else:
                pairs.append(pair(run,x,y))
        n=len(pairs)
        both=sum(bool(p and p['successes']==2) for p in pairs)
        goals=[]
        for g in (0,1):
            subset=group[g::2]
            k=sum(s['success'] for s in subset)
            goals.append(dict(goal=g,success=k,scheduled=n,wilson=interval(k,n),**counts(subset)))
        return dict(pairs=pairs,both=both,wilson=interval(both,n),goals=goals,
            scheduled=len(group),**counts(group),incomparable=sum(not p or p.get('status')=='BLOCKED' for p in pairs),
            success=sum(s['success'] for s in group),failure=sum(not s['success'] and s['status'] not in ('NOT_RUN','INTERRUPTED') for s in group),
            status={k:sum(s['status']==k for s in group) for k in ('NOT_RUN','SYSTEM_ERROR','TIMEOUT','SORT_ENDED','PHYSICAL_FAIL','BLOCKED','INTERRUPTED')},
            excluded=0,drop=sum(bool(s.get('drop')) for s in group),collision=sum(bool(s.get('collision')) for s in group))
    ledger={}
    for case,chain in history.items():
        ledger[case]=[]
        for position,v in enumerate(chain):
            f=run/v['attempt']
            end=read_json(f/'end.json') if (f/'end.json').exists() else v
            if 'sim_time' not in end:
                end=lines(f,'startup')[0]
            ledger[case].append(dict(attempt=v['attempt'],ordinal=position+1,status=v['status'],success=v['success'],
                ticks=v['ticks'],step=end['step'],sim_time=end.get('sim_time'),unrecorded_possible=v.get('unrecorded_possible',False)))
    result=dict(comparison='BLOCKED' if interrupted or any(s['status'] in ('NOT_RUN','BLOCKED','SYSTEM_ERROR') for s in scores)
                else 'COMPLETE',plan=plan,items=scores,interrupted=interrupted,history=ledger,**counts(scores),
                val=summarize(scores[:24]),offset=summarize(scores[24:]))
    a.out.mkdir()
    atomic(a.out/'metrics.json',result)
    for group in ('val','offset'):
        print(group,{k:v for k,v in result[group].items() if k!='pairs'})
