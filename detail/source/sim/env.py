"""Single-source state, observation and evaluation logs."""
from pathlib import Path
import json
import uuid
import numpy as np
import mujoco as mj
from PIL import Image
from sim.scene import scene
from sim.robot import HOME, reset, step, gap


class Environment:
    def __init__(self, config, out, variant=0, inspect=False, reverse=False, seed=1, placement=None):
        self.out=Path(out)
        self.out.mkdir(exist_ok=True,parents=True)
        self.m=scene(config,variant,inspect)
        self.d=mj.MjData(self.m)
        self.renderer=mj.Renderer(self.m,256,256)
        self.cfg=json.loads(Path(config).read_text(encoding='utf8'))
        self.variant,self.inspect,self.reverse=variant,inspect,reverse
        self.placement=placement
        self.initialize(seed)

    def initialize(self, seed):
        self.episode=uuid.uuid4().hex
        self.seed=seed
        self.tick=0
        self.goal=HOME.copy()
        self.closure=0
        rng=np.random.default_rng(seed)
        if self.inspect:
            self.goal=np.array([0,.30,1.72,0,np.pi-2.02,np.pi/2])
            self.closure=.42
            xyz=self.cfg['inspect_target']
            a=np.pi if self.reverse else 0
        else:
            xyz=[rng.uniform(*self.cfg[k]) for k in ('x','y')]+[.019]
            a=np.deg2rad(rng.uniform(*self.cfg['yaw_deg']))
        if self.placement is not None:
            x,y,deg=self.placement
            if self.inspect or any(not self.cfg[k][0]<=v<=self.cfg[k][1]
                                   for k,v in zip(('x','y','yaw_deg'),self.placement)):
                raise ValueError('placement outside workspace')
            xyz=[x,y,.019]
            a=np.deg2rad(deg)
        reset(self.m,self.d,self.goal)
        self.d.qpos[-7:]=*xyz,np.cos(a/2),0,0,np.sin(a/2)
        mj.mj_forward(self.m,self.d)

    def advance(self):
        step(self.m,self.d,self.goal,self.closure)
        self.tick+=25

    def images(self):
        frames=[]
        for name in ('work','inspect'):
            self.renderer.update_scene(self.d,camera=name)
            frames.append(self.renderer.render())
        return frames

    def record(self,frames,event='sample',save=False):
        d=self.d
        fid=f'{self.episode}_{self.tick}'
        obs=dict(run_id=self.out.name,episode_id=self.episode,seed=self.seed,sim_step=self.tick,
                 sim_time=d.time,phase='G1',source='LIVE',policy_mode='MANUAL',event=event,
                 q=d.qpos[:6].tolist(),velocity=d.qvel[:6].tolist(),gap=gap(self.m,d),
                 frame_id=fid,action_id=fid,goal=[*self.goal,self.closure])
        if save:
            for camera,image in zip(('work','inspect'),frames):
                obs[camera]=fid+'_'+camera+'.png'
                Image.fromarray(image).save(self.out/obs[camera])
        evaluation=dict(frame_id=fid,pose=d.qpos[-7:].tolist(),variant=self.variant,
                        contacts=[(c.geom.tolist(),c.dist) for c in d.contact])
        for name,row in [('state',obs),('evaluation',evaluation)]:
            with (self.out/(name+'.jsonl')).open('a',encoding='utf8') as log:
                log.write(json.dumps(row,allow_nan=False)+'\n')

    def close(self):
        self.renderer.close()
