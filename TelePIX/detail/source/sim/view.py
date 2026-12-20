"""Live manual inspection of MuJoCo state and synchronized cameras."""
import argparse
from collections import deque
import json
from pathlib import Path
import time
import uuid
import glfw
import numpy as np
import mujoco as mj
import mujoco.viewer
from sim.env import Environment
from sim.robot import gap


def camera_state(view):
    cam = view.cam
    return dict(type=int(cam.type), fixedcamid=int(cam.fixedcamid),
                trackbodyid=int(cam.trackbodyid), lookat=cam.lookat.tolist(),
                azimuth=cam.azimuth, elevation=cam.elevation, distance=cam.distance)


def record_display(out, env, mode, paused, camera, groups, **details):
    row = dict(episode=env.episode, step=env.tick, sim_time=env.d.time,
               source='LIVE', policy_mode=mode, paused=paused, camera=camera,
               geomgroup=groups, **details)
    with (out/'viewer.jsonl').open('a',encoding='utf8') as log:
        log.write(json.dumps(row,allow_nan=False)+'\n')


def main(config, out, smoke=False):
    out=out/uuid.uuid4().hex
    mode=0
    while True:
        keys=deque()
        paused=True
        selected=0
        env=Environment(config,out,max(0,mode-1)//2,mode>0,mode>0 and mode%2==0)
        m,d=env.m,env.d
        cycle=False
        try:
            with mujoco.viewer.launch_passive(m,d,key_callback=keys.append,
                                             show_left_ui=False,show_right_ui=False) as view:
                view.cam.lookat[:]=[.45,0,.35]
                view.cam.distance=1.8
                view.cam.azimuth=115
                view.cam.elevation=-24
                seq=iter(map(ord,'NPPR769GN8NCSVS' if mode==0 else 'NSX'))
                dirty=True
                previous_camera=None
                while view.is_running():
                    start=time.monotonic()
                    if smoke:
                        keys.append(next(seq,ord('X')))
                    code=keys.popleft() if keys else None
                    key=chr(code) if code is not None and code>=0 else ''
                    if key=='X':
                        break
                    if key=='V':
                        mode=(mode+1)%7
                        cycle=True
                        break
                    if key=='P':
                        paused=not paused
                    save=key=='S' or dirty
                    with view.lock():
                        if key=='R':
                            env.initialize(env.seed)
                            paused=True
                            save=True
                        if key in ('6','7'):
                            selected=(selected+(1 if key=='7' else -1))%6
                        elif code is not None and glfw.KEY_KP_1<=code<=glfw.KEY_KP_6:
                            selected=code-glfw.KEY_KP_1
                        if key in ('8','9') or code in (glfw.KEY_KP_SUBTRACT,glfw.KEY_KP_ADD):
                            delta=.05 if key=='9' or code==glfw.KEY_KP_ADD else -.05
                            env.goal[selected]=np.clip(env.goal[selected]+delta,
                                                       *m.jnt_range[selected])
                        if key=='G':
                            env.closure=float(env.closure<.5)
                        if key=='C':
                            collision=not view.opt.geomgroup[3]
                            view.opt.geomgroup[:]=[1,not collision,not collision,collision,0,0]
                        if not paused or key=='N':
                            env.advance()
                        camera=camera_state(view)
                        groups=view.opt.geomgroup.tolist()
                        dirty=dirty or not paused or bool(key)
                        overlay=f'J{selected+1}   6/7 prev/next   8/9 -/+ 0.05 rad'
                        if dirty:
                            frames=env.images()
                            env.record(frames,key or 'sample',save)
                            print('MANUAL LIVE',env.episode,env.tick,round(d.time,4),'pause',paused,
                                  'axis',selected+1,'ctrl',d.ctrl.round(3),'q',d.qpos[:6].round(3),
                                  'pad mm',round(1000*gap(m,d),2),
                                  'contacts',d.ncon,'B/C NOT_IMPLEMENTED',flush=True)
                        if dirty or camera!=previous_camera:
                            fid=f'{env.episode}_{env.tick}'
                            files={name:f'{fid}_{name}.png' for name in ('work','inspect')} if save else {}
                            record_display(out,env,'MANUAL',paused,camera,groups,
                                           key=key,frame_id=fid,files=files,overlay=overlay,
                                           selected_axis=selected+1,status='RUNNING')
                            previous_camera=camera
                    if dirty:
                        view.set_texts((mj.mjtFont.mjFONT_NORMAL,mj.mjtGridPos.mjGRID_TOPLEFT,
                                        overlay,None))
                        view.set_images([(mj.MjrRect(j*256,0,256,256),rgb) for j,rgb in enumerate(frames)])
                        dirty=False
                    view.sync()
                    time.sleep(max(.001,.05-time.monotonic()+start))
        finally:
            env.close()
            print('LIVE ended',env.tick,out,flush=True)
        if not cycle:
            return


def expert_view(args):
    from tools.check_g2 import Attempt

    run_id = uuid.uuid4().hex
    while True:
        keys = deque()
        run = Attempt(args,args.case,args.goal,run_id=run_id)
        env = run.env
        reset = False
        paused = True
        stop_reason = 'viewer window closed'
        try:
            with mujoco.viewer.launch_passive(env.m,env.d,key_callback=keys.append,
                                               show_left_ui=False,show_right_ui=False) as view:
                view.cam.lookat[:] = [.45,0,.35]
                view.cam.distance = 1.8
                view.cam.azimuth = 115
                view.cam.elevation = -24
                previous_display = None
                while view.is_running():
                    start = time.monotonic()
                    key = keys.popleft() if keys else None
                    phase = run.expert.phase
                    with view.lock():
                        if key in (ord('X'), ord('R')):
                            reset = key == ord('R')
                            stop_reason = 'R reset' if reset else 'X exit'
                            run.record_event('reset' if reset else 'exit', paused=paused,
                                             reason=stop_reason)
                            break
                        if key == ord('P'):
                            paused = not paused
                            run.record_event('pause' if paused else 'resume', paused=paused,
                                             reason='P')
                        if run.meta['status'] == 'RUNNING':
                            if not paused or key == ord('N'):
                                previous_step = env.tick
                                run.advance()
                                run.frames = env.images()
                                if key == ord('N'):
                                    run.record_event('step', paused=paused, reason='N',
                                                     previous_step=previous_step)
                                if args.pause_at_phase and phase != run.expert.phase:
                                    paused = True
                                    run.record_event('phase_pause', paused=paused,
                                                     reason='phase transition', previous_phase=phase)
                            if run.meta['status'] == 'RUNNING' and key == ord('S'):
                                run.snapshot('manual', paused=paused, reason='S')
                        if run.frames is None:
                            run.frames = env.images()
                        camera = camera_state(view)
                        groups = view.opt.geomgroup.tolist()
                    view.set_images([(mj.MjrRect(j*256,0,256,256),img)
                                     for j,img in enumerate(run.frames)])
                    rows = [
                        ('EXPERT / LIVE', run.meta['status'] + (' / PAUSED' if paused else '')),
                        ('Phase', run.expert.phase),
                        ('Step / time', f'{env.tick} / {env.d.time:.2f}s'),
                        ('L/R force (N)', ' / '.join(str(round(f,2)) for f in run.expert.support)),
                        ('Gap (mm)', f'{1000*gap(env.m,env.d):.2f}'),
                        ('Destination', str(run.expert.goal_index)),
                        ('Capture 1', run.capture_ids[0] if run.capture_ids else ''),
                        ('Capture 2', run.capture_ids[1] if len(run.capture_ids)>1 else ''),
                        ('B / ACT', 'NOT_IMPLEMENTED'),
                        ('P Pause/resume | N Step | R Reset', 'S Save | X Exit'),
                    ]
                    if run.expert.target is not None:
                        from sim.expert import pads, pose, rotation
                        actual = pads(env.d)
                        target,axes = run.expert.target
                        angle = np.rad2deg(np.linalg.norm(rotation(axes@pose(env.d.site('flange'))[1].T)))
                        rows += [('Target pad (m)',str(target.round(3))),
                                 ('Actual pad (m)',str(actual.round(3))),
                                 ('Pad error (mm)',f'{1000*np.linalg.norm(actual-target):.2f}'),
                                 ('Rotation error (deg)',f'{angle:.2f}')]
                    if 'error' in run.meta:
                        rows.append(('Outcome',run.meta['error']))
                    display = (env.tick, run.events, camera, groups, rows)
                    if display != previous_display:
                        record_display(run.out,env,'EXPERT',paused,camera,groups,
                                       run_id=run_id,attempt=run.out.name,event_id=run.events,
                                       frame_id=f'{env.episode}_{env.tick:05d}',
                                       overlay=rows,status=run.meta['status'])
                        previous_display = display
                    view.set_texts((mj.mjtFont.mjFONT_NORMAL,mj.mjtGridPos.mjGRID_TOPLEFT,
                                    '\n'.join(row[0] for row in rows),'\n'.join(row[1] for row in rows)))
                    view.sync()
                    time.sleep(max(.001,.05-time.monotonic()+start))
                if stop_reason == 'viewer window closed':
                    run.record_event('exit', paused=paused, reason=stop_reason)
        finally:
            run.close(stop_reason)
        if not reset:
            return


if __name__=='__main__':
    from tools.check_g2 import options
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='configs/g1.json')
    p.add_argument('--out',type=Path,default=Path('artifacts/g1/view'))
    p.add_argument('--smoke',action='store_true')
    options(p)
    p.add_argument('--expert',action='store_true')
    p.add_argument('--pause-at-phase',action='store_true')
    opts=p.parse_args()
    if opts.expert:
        if opts.out == Path('artifacts/g1/view'):
            opts.out = Path('artifacts/g2/view')
        expert_view(opts)
    else:
        main(opts.config,opts.out,opts.smoke)
