"""Run and inspect physical G2 development attempts."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import subprocess

import sys
import time
import uuid

import mujoco as mj
import numpy as np
from PIL import Image

from sim.env import Environment
from sim.expert import Expert, Failure, pads
from sim.robot import gap, step
from sim.expert_evaluation import optical_quality


def dump(data):
    return json.dumps(data, default=lambda x: x.tolist(), allow_nan=False)


class Attempt:
    def __init__(self, args, case, goal, run_id=None, attempt_id=None, *, placement_override=None):
        self.args = args
        self.out = args.out / (attempt_id or uuid.uuid4().hex)
        self.out.mkdir(parents=True)
        self.start = time.monotonic()
        self.expected_source = getattr(args,'source_commit',None)
        self.env = self.expert = None
        self.files = {}
        self.frames = None
        self.events = 0
        self.capture_ids = []
        self.part_speeds = deque(maxlen=125)
        self.last_phase = ''
        self.last_action = None
        self.last_delta = np.zeros(7)
        self.last_normal_step = 0
        self.goal = goal
        self.meta = dict(run_id=run_id or self.out.name, attempt=self.out.name,
                         case=case, through=args.through, goal=goal,
                         argv=sys.argv, python=sys.executable, version=mj.__version__,
                         python_version=sys.version, numpy=np.__version__,
                         start=time.time(), status='RUNNING')
        self.report()
        try:
            self.cfg = json.loads(Path('configs/g2.json').read_text())
            if placement_override is None:
                x, y, angle, variant = self.cfg['cases'][case]
                seed = 22001 + list(self.cfg['cases']).index(case)
            else:
                x, y, angle, variant, seed = placement_override
                if (args.through != 'F' or variant not in (0, 1, 2) or goal not in (0, 1)
                        or type(seed) is not int or seed < 0 or not np.isfinite([x, y, angle]).all()):
                    raise ValueError('invalid explicit expert attempt placement')
            self.meta.update(placement=[x,y,angle], variant=variant, seed=seed)
            root = Path(__file__).resolve().parents[1]
            commit = subprocess.check_output(
                ['git','rev-parse','HEAD'], cwd=root, text=True).strip()
            self.meta['source_commit'] = commit
            if self.expected_source is not None and self.expected_source != commit:
                raise ValueError(f'source commit mismatch: requested {self.expected_source}, actual {commit}')
            self.env = Environment(args.config, self.out, variant, seed=seed, placement=(x,y,angle))
            config = Path(args.config).resolve()
            self.meta.update(episode=self.env.episode,
                             initial_part_pose=self.env.d.qpos[-7:].copy(),
                             initial_step=self.env.tick, initial_sim_time=self.env.d.time,
                             cwd=str(Path.cwd()), config=str(config),
                             config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                             frames=args.frames, skip_close=args.skip_close,
                             skip_capture=args.skip_capture, capture_timeout=args.capture_timeout,
                             second_offset=args.second_offset,
                             pause_at_phase=getattr(args,'pause_at_phase',False))
            self.meta['files'] = {
                str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for pattern in ('sim/*.py', 'tools/check_g2.py', 'assets/**/*.xml', 'configs/g*.json')
                for p in sorted(root.glob(pattern))
            }
            for path in sorted(Path('artifacts/g1/generated').glob('*')):
                if path.is_file():
                    self.meta['files'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            self.meta['model_sha256'] = hashlib.sha256(
                self.model_bytes()).hexdigest()
            self.expert = Expert(self.env, self.cfg, self.emit)
            self.expert.skip_close = args.skip_close
            self.expert.capture_frame = self.capture_frame
            self.expert.second_offset = args.second_offset
            self.seq = self.expert.sequence(args.through, self.get_goal)
            self.report()
        except BaseException as exc:
            self.meta.update(status='FAIL', error=str(exc), elapsed=time.monotonic()-self.start)
            try:
                self.report()
            finally:
                if self.env is not None:
                    self.env.close()
            raise

    def model_bytes(self):
        m = self.env.m
        buf = np.empty(mj.mj_sizeModel(m), dtype=np.uint8)
        mj.mj_saveModel(m, None, buf)
        return buf.tobytes()

    def report(self):
        temp = self.out / 'result.tmp'
        temp.write_text(dump(self.meta), encoding='utf8')
        temp.replace(self.out / 'result.json')
        print(dump({k:v for k,v in self.meta.items() if k != 'files'}), flush=True)

    def capture_frame(self, face, target):
        if self.args.capture_timeout == face:
            return False
        row = self.observation()
        if self.args.skip_capture == face:
            raise Failure(f'capture {face} missing')
        if any(frame.shape != (256,256,3) or frame.dtype != np.uint8 or frame.max() == 0
               for frame in self.frames):
            raise Failure(f'capture {face} invalid RGB')
        capture_id = f'{self.env.episode}_{self.env.tick:05d}_face{face}'
        self.snapshot(f'face{face}')
        self.emit('captures',dict(capture_id=capture_id, frame_id=row['frame_id'], face=face))
        self.capture_ids.append(capture_id)
        result = optical_quality(self.env, face, target, self.part_speeds)
        self.emit('optics',dict(capture_id=capture_id, **result))
        self.expert.metrics[f'capture{face}'] = result
        return True

    def get_goal(self):
        return self.goal

    def emit(self, name, data):
        if name not in self.files:
            self.files[name] = (self.out / (name+'.jsonl')).open('x', encoding='utf8', buffering=1)
        self.files[name].write(dump(dict(step=self.env.tick, phase=self.expert.phase, **data))+'\n')

    def record_event(self, tag, *, step_time=None, **details):
        self.events += 1
        env = self.env
        tick, sim_time = (env.tick, env.d.time) if step_time is None else step_time
        row = dict(step=tick, phase=self.expert.phase, sim_time=sim_time,
                   run_id=self.meta['run_id'], attempt=self.out.name,
                   episode=env.episode, event_id=self.events, event=tag, **details)
        with (self.out / 'events.jsonl').open('a', encoding='utf8') as log:
            log.write(dump(row)+'\n')

    def snapshot(self, tag, **details):
        files = {}
        for camera in ('overview', 'inspect', 'work', 'clearance'):
            self.env.renderer.update_scene(self.env.d, camera=camera)
            name = f'{self.env.tick:05d}_{self.events+1:03d}_{tag}_{camera}.png'
            self.store_png(name, self.env.renderer.render())
            files[camera] = name
        self.record_event(tag, files=files, **details)

    def store_png(self, name, rgb, *, once=False):
        path = self.out / name
        if not once or not path.exists():
            Image.fromarray(rgb).save(path)

    def observation(self):
        env = self.env
        d = env.d
        fid = f'{env.episode}_{env.tick:05d}'
        self.frames = env.images()
        row = dict(frame_id=fid, source='LIVE', policy_mode='EXPERT', sim_time=d.time,
                   q=d.qpos[:6], velocity=d.qvel[:6], gap=gap(env.m,d))
        if self.args.frames:
            for name, rgb in zip(('work','inspect'), self.frames):
                filename = f'{fid}_{name}.png'
                self.store_png(filename, rgb, once=True)
                row[name] = filename
        return row

    def advance(self):
        env, expert = self.env, self.expert
        d = env.d
        failed_step = None
        try:
            q, c = next(self.seq)
            if self.last_phase != expert.phase:
                self.snapshot(expert.phase)
                self.emit('phases',dict(previous=self.last_phase,boundary=True,
                                        reason='empty-arm rehearsal' if self.args.through=='A' else expert.phase_reason()))
                self.last_phase = expert.phase
            if expert.checkpoint:
                self.snapshot(expert.checkpoint)
                expert.checkpoint = ''
            obs = self.observation()
            self.emit('observations', obs)
            action_id = f'{env.episode}_{env.tick//25}'
            command = np.r_[q,c]
            delta = np.zeros(7) if self.last_action is None else command-self.last_action
            self.emit('actions', dict(frame_id=obs['frame_id'], action_id=action_id,
                                      action=command, ctrl_before=d.ctrl, delta=delta,
                                      command_acceleration=(delta-self.last_delta)/.05**2,
                                      next_step=env.tick+25))
            self.last_action,self.last_delta = command,delta
            start = env.tick
            controls = [] if getattr(self.args, 'record_controls', False) else None
            try:
                for _ in range(25):
                    before_qpos = d.qpos.copy()
                    before_qvel = d.qvel.copy()
                    before_time = d.time
                    increment_limited = abs(q-d.ctrl[:6])>.002
                    failure_stage = 'step'
                    attempted_step = env.tick + 1
                    try:
                        step(env.m,d,q,c,n=1)
                        env.tick += 1
                        if controls is not None:
                            controls.append(d.ctrl.tolist())
                        failure_stage = 'observe'
                        velocity = [np.linalg.norm(d.qvel[-6:-3]), np.linalg.norm(d.qvel[-3:])]
                        self.part_speeds.append(velocity)
                        expert.observe(increment_limited)
                    except BaseException as exc:
                        failed_step = dict(step_time=(self.last_normal_step, before_time),
                                           last_observation_id=obs['frame_id'], action_id=action_id)

                        def finite_or_null(values):
                            return [float(x) if np.isfinite(x) else None for x in values]

                        self.emit('physical_error', dict(error=str(exc),
                                  action_id=action_id, action_frame_id=obs['frame_id'],
                                  attempt=self.out.name, episode=env.episode,
                                  failure_stage=failure_stage, attempted_step=attempted_step,
                                  last_normal_step=self.last_normal_step,
                                  previous_time_s=before_time, state_time_s=d.time,
                                  qpos_delta=finite_or_null(d.qpos-before_qpos),
                                  qvel_delta=finite_or_null(d.qvel-before_qvel),
                                  warning_counts=d.warning.number, warning_info=d.warning.lastinfo))
                        raise
                    self.last_normal_step = env.tick
            except BaseException:
                if controls is not None:
                    self.emit('physics_ctrl', dict(action_id=action_id, start_step=start, controls=controls))
                self.emit('transitions', dict(action_id=action_id, applied_steps=env.tick-start,
                                              incomplete=True, next_frame_id=None))
                raise
            else:
                if controls is not None:
                    self.emit('physics_ctrl', dict(action_id=action_id, start_step=start, controls=controls))
                self.emit('transitions',dict(action_id=action_id, applied_steps=env.tick-start,
                                             next_frame_id=f'{env.episode}_{env.tick:05d}'))
            self.emit('eval', dict(part=d.qpos[-7:], pad=pads(d), ctrl_after=d.ctrl, q=d.qpos[:6]))
            return True
        except StopIteration:
            metrics = expert.metrics
            invalid = any(name in metrics and not metrics[name]['valid']
                          for name in ('capture1','capture2'))
            if invalid:
                self.finish('FAIL','optical coverage or stability')
            else:
                self.finish('DONE')
        except Failure as exc:
            self.finish('FAIL', str(exc), failed_step=failed_step)
        except ArithmeticError as exc:
            if failed_step is not None and getattr(self.args, 'record_controls', False):
                self.finish('FAIL', str(exc), failed_step=failed_step)
            else:
                self.finish('INTERRUPTED', repr(exc), failed_step=failed_step)
                raise
        except BaseException as exc:
            self.finish('INTERRUPTED', repr(exc), failed_step=failed_step)
            raise
        return False

    def finish(self, status, error=None, *, failed_step=None):
        if self.meta['status'] != 'RUNNING':
            return
        self.meta.update(status=status, elapsed=time.monotonic()-self.start)
        if error is not None:
            self.meta['error'] = error
        try:
            if self.expert:
                self.meta.update(ticks=self.env.tick, metrics=self.expert.metrics,
                                 last_normal_step=self.last_normal_step)
                if failed_step is None:
                    self.emit('observations', self.observation())
                    self.snapshot(status.lower())
                else:
                    self.record_event(status.lower(), **failed_step)
        finally:
            self.report()
            for log in self.files.values():
                log.close()

    def close(self, reason='viewer closed or attempt reset'):
        try:
            self.finish('INTERRUPTED', reason)
        finally:
            if self.env:
                self.env.close()


def attempt(args, case, goal):
    run = Attempt(args,case,goal)
    try:
        while run.advance():
            pass
        return run.meta['status']=='DONE'
    finally:
        run.close()


def options(p):
    p.add_argument('--through', choices=list('ABCDEF'), default='F')
    p.add_argument('--case', default='center')
    p.add_argument('--goal', type=int, default=0)
    p.add_argument('--frames', action='store_true')
    p.add_argument('--skip-close', action='store_true')
    p.add_argument('--skip-capture', type=int, choices=(1,2))
    p.add_argument('--capture-timeout',type=int,choices=(1,2))
    p.add_argument('--second-offset',type=float,choices=(-.005,0.,.005),default=0.)


def panel(args):
    cfg = json.loads(Path('configs/g2.json').read_text())
    if args.suite == 'dev':
        cases = [dict(case=name,goal=goal,second_offset=0.) for name in cfg['cases'] for goal in (0,1)]
    elif args.suite == 'offsets':
        cases = [dict(case='center',goal=goal,second_offset=offset)
                 for offset in (-.005,.005) for goal in (0,1)]
    else:
        cases = [
            dict(case='center', goal=0, through='C', skip_close=True, expect='no bilateral contact'),
            dict(case='center', goal=0, skip_capture=2, expect='capture 2 missing'),
            dict(case='center', goal=2, expect='invalid destination'),
            dict(case='center', goal=0, capture_timeout=2, expect='timeout'),
        ]
    out = args.out / ('panel_'+args.suite+'_'+uuid.uuid4().hex)
    out.mkdir(parents=True)
    for i, row in enumerate(cases,1):
        row.update(index=i,status='NOT_RUN')
    def save():
        pending = out / 'panel.tmp'
        pending.write_text(dump(cases),encoding='utf8')
        pending.replace(out / 'panel.json')
    save()
    for row in cases:
        local = argparse.Namespace(**vars(args))
        for name in ('second_offset','through','skip_close','skip_capture','capture_timeout'):
            if name in row:
                setattr(local,name,row[name])
        row.update(status='RUNNING',attempt=uuid.uuid4().hex)
        save()
        try:
            run = Attempt(local,row['case'],row['goal'],run_id=out.name,
                          attempt_id=row['attempt'])
        except BaseException as exc:
            row.update(status='FAIL',error=str(exc))
            save()
            raise
        try:
            while run.advance():
                pass
        finally:
            run.close()
            result = run.meta
            row.update(status=result['status'],metrics=result.get('metrics',{}),
                       error=result.get('error'),ticks=result.get('ticks'),elapsed=result.get('elapsed'))
            save()
    done = sum(r['status']=='DONE' for r in cases)
    grasped = sum(r['metrics'].get('lift_ticks',0)>=250 for r in cases)
    inspected = sum(all(r['metrics'].get('capture'+str(i),{}).get('valid',False)
                        for i in (1,2)) for r in cases)
    executed = sum((args.out / r['attempt'] / 'command.jsonl').exists() for r in cases)
    placed = sum(r['metrics'].get('placement',{}).get('valid',False) and
                 r['metrics']['placement']['stable_ticks']>=250 for r in cases)
    summary = dict(suite=args.suite, scheduled=len(cases), started=len(cases),
                   done=done, grasped=grasped, inspected=inspected, goals_executed=executed,
                   placed=placed, failures=sum(r['status']=='FAIL' for r in cases))
    (out/'summary.json').write_text(dump(summary),encoding='utf8')
    print(dump(summary),flush=True)
    if args.suite=='negative':
        return all(r['status']=='FAIL' and r['error']==r['expect'] for r in cases)
    if args.suite=='offsets':
        return done==len(cases)
    successful = [r for r in cases if r['status']=='DONE']
    return (len({tuple(cfg['cases'][r['case']][:2]) for r in successful})>=2 and
            {r['goal'] for r in successful}=={0,1} and
            {cfg['cases'][r['case']][3] for r in successful}=={0,1,2})


def main():
    p = argparse.ArgumentParser()
    options(p)
    p.add_argument('--config', default='configs/g1.json')
    p.add_argument('--out', type=Path, default=Path('artifacts/g2'))
    p.add_argument('--suite',choices=('dev','offsets','negative'))
    p.add_argument('--source-commit')
    args = p.parse_args()
    if args.suite and args.through != 'F':
        p.error('--suite requires --through F')
    ok = panel(args) if args.suite else attempt(args,args.case,args.goal)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
