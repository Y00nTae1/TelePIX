"""G2 physical expert. Only the IK scratch state is posed kinematically."""
from itertools import product
import numpy as np
import mujoco as mj
from sim.robot import HOME, gap

DOWN=np.array([[0.,1,0],[1,0,0],[0,0,-1]])
norm=np.linalg.norm


def yaw(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


def rotation(R):
    q=np.empty(4)
    mj.mju_mat2Quat(q,np.ascontiguousarray(R).ravel())
    v=np.empty(3)
    mj.mju_quat2Vel(v,q,1.)
    return v


def pose(item):
    return item.xpos.copy(),item.xmat.reshape(3,3).copy()


def pads(d):
    return np.mean([d.geom(side+'_pad'+i).xpos for side in ('left','right')
                    for i in ('1','2')],axis=0)


class Failure(RuntimeError):
    pass


def require(condition,reason):
    if not condition:
        raise Failure(reason)


class Expert:
    def __init__(self,env,cfg,emit):
        self.env,self.cfg,self.emit=env,cfg,emit
        self.m,self.d=env.m,env.d
        self.tmp=mj.MjData(self.m)
        self.phase=''
        self.target=None
        self.checkpoint=''
        self.metrics={'slip':0.,'turn':0.,'max_loss':0}
        self.part=self.m.body('part').id
        self.padids={self.m.geom(side+'_pad'+str(i)).id:j
                     for j,side in enumerate(('left','right')) for i in (1,2)}
        self.table=self.m.geom('table').id
        self.support=np.zeros(2)
        self.loss=0
        self.held=False
        self.table_contact=False
        self.goal_index=None
        self.empty_rehearsal=False
        self.floor=False
        self.release=False
        self.placed_ticks=0
        self.lift_ticks=0
        self.q=HOME.copy()
        self.closure=0.
        self.phase_tick=0
        self.inspect=np.array(env.cfg['inspect_target'])
        self.corners=np.array(list(product((-.04,.04),(-.02,.02),(-.018,.018))))

    def ik(self,p,R):
        # Target world pose of the measured pad midpoint with flange axes.
        m,d=self.m,self.tmp
        pf,rf=pose(self.d.site('flange'))
        goal=p-R@rf.T@(pads(self.d)-pf)
        self.target=(p,R)
        d.qpos[:]=self.d.qpos
        lo,hi=m.jnt_range[:6].T
        J=np.zeros((6,m.nv))
        def residual():
            f,A=pose(d.site('flange'))
            return np.r_[goal-f,.2*rotation(R@A.T)]
        def error(q):
            d.qpos[:6]=q
            mj.mj_forward(m,d)
            return residual()
        for seed in [self.q,HOME,self.q+[0,-.1,.2,0,-.1,0]]:
            q=np.clip(seed,lo,hi)
            sigma=None
            for _ in range(100):
                r=error(q)
                if norm(r)<1e-6:
                    self.emit('ik',dict(target=p,R=R,q=q,residual=r,sigma=sigma))
                    return q
                mj.mj_jacSite(m,d,J[:3],J[3:],m.site('flange').id)
                j=J[:,:6].copy()
                j[3:]*=.2
                sigma=np.linalg.svd(j,compute_uv=False)[-1]
                dq=j.T@np.linalg.solve(j@j.T+np.eye(6)*max(.001,.025-sigma)**2,r)
                dq/=max(1,norm(dq)/.25)
                for scale in [1,.5,.25,.1,.01]:
                    trial=np.clip(q+scale*dq,lo,hi)
                    if norm(error(trial))<norm(r):
                        q=trial
                        break
                else:
                    break
        # The scratch state still holds the last tested candidate.
        mj.mj_jacSite(m,d,J[:3],J[3:],m.site('flange').id)
        jac = J[:,:6].copy()
        jac[3:] *= .2
        tested = d.qpos[:6]
        self.emit('ik_failure',dict(target=p,R=R,r=r,sigma=sigma,
                                    tested_q=tested,residual=residual(),
                                    minimum_sigma=np.linalg.svd(jac,compute_uv=False)[-1],
                                    limit_margin=np.minimum(tested-lo,hi-tested),
                                    geoms=[contact.geom for contact in d.contact]))
        raise Failure('IK_FAIL')

    def tick(self,q,c):
        delta = q-self.q
        if not np.max(abs(delta))<=.040001:
            self.emit('physical_error',dict(error='discontinuity', command_delta=delta,
                                            last_normal_step=self.env.tick,
                                            state_time_s=self.d.time))
            raise Failure('discontinuity')
        if self.phase!=self.env_phase:
            self.phase_tick=self.env.tick
            self.env_phase=self.phase
        require(self.env.tick-self.phase_tick<500*self.cfg['timeout'][self.phase]
                and self.env.tick<37500,'timeout')
        self.q,self.closure=q.copy(),c
        yield q,c

    def hold(self,n):
        for _ in range(n):
            yield from self.tick(self.q,self.closure)

    def move(self,p,R,n=14):
        start=self.q.copy()
        end=self.ik(p,R)
        count=max(n,int(np.ceil(np.max(abs(end-start))*1.875/.04)))
        path=[]
        self.tmp.qpos[:]=self.d.qpos
        for t in np.arange(1,count+1)/count:
            u=t**3*(10+t*(-15+6*t))
            q=start+u*(end-start)
            self.tmp.qpos[:6]=q
            mj.mj_forward(self.m,self.tmp)
            if self.held:
                _, axes = pose(self.tmp.site('flange'))
                xyz = pads(self.tmp) + axes@self.offset
                quat = np.empty(4)
                mj.mju_mat2Quat(quat,np.ascontiguousarray(axes@self.basis).ravel())
                self.tmp.qpos[-7:] = [*xyz,*quat]
                mj.mj_forward(self.m,self.tmp)
            for contact in self.tmp.contact:
                a,b = map(int,contact.geom)
                if not self.allowed_contact(a,b):
                    self.emit('path_collision',dict(q=q, geoms=[a,b], fraction=t))
                    raise Failure('robot path collision '+str(contact.geom))
            path.append(q)
        for q in path:
            yield from self.tick(q,self.closure)
        yield from self.hold(7)
        err=norm(pads(self.d)-p)
        ang=norm(rotation(R@pose(self.d.site('flange'))[1].T))
        joint=np.max(abs(self.d.qpos[:6]-self.q))
        self.emit('reach',dict(position=err,angle=ang,joint=joint,actual=pads(self.d)))
        require(err<=.005 and ang<=np.deg2rad(3) and joint<=.02,'tracking')

    def clearance(self):
        d=self.d
        obj,R=pose(d.body('part'))
        mid=pads(d)
        diff=d.geom('right_pad1').xpos-d.geom('left_pad1').xpos
        axis=diff/norm(diff)
        width=abs(axis@R)@np.array([.08,.04,.036])
        offset=axis@(mid-obj)
        bottom=self.pad_bottom()
        margins=(gap(self.m,d)-width)/2+np.array([-offset,offset])
        return dict(bottom=bottom,margins=margins,gap=gap(self.m,d),tcp_offset=mid-d.site('tcp_nominal').xpos)

    def pad_bottom(self):
        bottom = [np.inf, np.inf]
        for geom_id, side in self.padids.items():
            g = self.d.geom(geom_id)
            z = g.xpos[2]-abs(g.xmat.reshape(3,3)[2])@self.m.geom_size[geom_id]
            bottom[side] = min(bottom[side],z)
        return bottom

    def relative(self):
        A=pose(self.d.site('flange'))[1]
        p,R=pose(self.d.body('part'))
        return A.T@(p-pads(self.d)),A.T@R

    def allowed_contact(self, a, b):
        if self.m.geom_bodyid[b] != self.part:
            a,b = b,a
        if self.m.geom_bodyid[b] != self.part:
            return False
        if a == self.table:
            return self.empty_rehearsal or self.phase in ('settle','approach','grasp')
        if a in self.padids:
            return not self.empty_rehearsal and self.phase not in ('settle','approach')
        return self.phase == 'sort' and self.goal_index is not None and a == self.floor_id()

    def floor_id(self):
        return self.m.geom('ab'[self.goal_index]+'floor').id

    def observe(self, control_increment_limited=None):
        m,d=self.m,self.d
        self.support[:]=0
        self.table_contact=False
        self.floor=False
        details=[]
        bad=[]
        for i,contact in enumerate(d.contact):
            a,b=contact.geom
            sign=1 if m.geom_bodyid[b]==self.part else -1
            other=a if sign==1 else b
            on_part=m.geom_bodyid[b if sign==1 else a]==self.part
            wrench=np.empty(6)
            mj.mj_contactForce(m,d,i,wrench)
            details.append([int(a),int(b),contact.dist,wrench[0],norm(wrench[1:3]),
                           contact.friction[0],sign*contact.frame.reshape(3,3).T@wrench[:3]])
            if on_part and other==self.table and self.allowed_contact(int(a),int(b)):
                self.table_contact=True
            elif on_part and other in self.padids and self.allowed_contact(int(a),int(b)):
                self.support[self.padids[other]]+=wrench[0]
            elif on_part and self.phase=='sort' and self.goal_index is not None and other==m.geom('ab'[self.goal_index]+'floor').id:
                self.floor=True
            else:
                bad.append([int(a),int(b)])
        slip=turn=0.
        if self.held:
            v,A=self.relative()
            slip=norm(v-self.grip_offset)
            turn=np.rad2deg(norm(rotation(A@self.grip_basis.T)))
            self.loss=self.loss+1 if min(self.support)<=0 else 0
            for name,value in [('slip',slip),('turn',turn),('max_loss',self.loss)]:
                self.metrics[name]=max(self.metrics[name],value)
        height = d.body('part').xpos[2]-self.start[2] if self.held else 0.
        if self.phase == 'grasp':
            self.lift_ticks = self.lift_ticks+1 if height>=.05 and not self.table_contact else 0
        if self.release:
            self.placed_ticks = self.placed_ticks+1 if self.placement()['valid'] else 0
        relative, axes = self.relative() if self.held else (None,None)
        table = d.geom(self.table)
        table_top = table.xpos[2]+abs(table.xmat.reshape(3,3)[2])@m.geom_size[self.table]
        bottom = self.pad_bottom()
        limited = m.actuator_forcelimited.astype(bool)
        force = d.actuator_force
        lo,hi = m.actuator_forcerange.T
        arm_joints = m.actuator_trnid[:6, 0]
        arm_force = d.qfrc_actuator[m.jnt_dofadr[arm_joints]]
        arm_limited = m.jnt_actfrclimited[arm_joints].astype(bool)
        arm_lo, arm_hi = m.jnt_actfrcrange[arm_joints].T
        self.emit('contact',dict(forces=details,support=self.support,slip=slip,turn=turn,
                                 relative=relative,relative_axes=axes, loss=self.loss,
                                 placed_ticks=self.placed_ticks,floor=self.floor,
                                 lift_ticks=self.lift_ticks,height=height,table=self.table_contact,
                                 force=force[6],gap=gap(m,d),sim_time=d.time,
                                 qpos=d.qpos,qvel=d.qvel,activation=d.act,ctrl=d.ctrl,
                                 actuator_force=force,force_limited=limited,
                                 force_saturated=limited&((force<=lo)|(force>=hi)),
                                 arm_joint_actuator_torque_nm=arm_force,
                                 arm_joint_torque_limited=arm_limited,
                                 arm_joint_torque_saturated=arm_limited&((arm_force<=arm_lo)|(arm_force>=arm_hi)),
                                 control_increment_limited=control_increment_limited,
                                 pad_bottom_m=bottom,table_top_m=table_top,
                                 pad_table_clearance_m=np.asarray(bottom)-table_top))
        require(not bad,'collision '+str(bad))
        require(self.loss<25,'lost support')
        require(slip<=.005 and turn<=10,'slip or drop')
        require(np.all((d.qpos[:6]>=m.jnt_range[:6,0])&(d.qpos[:6]<=m.jnt_range[:6,1])),'joint limit')

    def ramp(self,c,n):
        for value in np.linspace(self.closure,c,n+1)[1:]:
            yield from self.tick(self.q,value)
        yield from self.hold(6)

    def sequence(self,through,goal):
        self.empty_rehearsal = through=='A'
        self.env_phase=''
        self.phase='settle'
        for c in np.linspace(0,self.cfg['open'],15):
            yield from self.tick(self.q,c)
        yield from self.hold(6)
        if through=='A':
            self.phase='approach'
            yield from self.move(np.array([.55,0,.0866]),DOWN)
            self.phase='transport'
            yield from self.move(self.inspect+[0,0,.0086],DOWN)
            self.phase='rotate'
            for i in range(1,5):
                yield from self.move(self.inspect+[0,0,.0086],yaw(i*np.pi/4)@DOWN)
            self.phase='sort'
            for x,y in self.cfg['bins']:
                yield from self.move(np.array([x,y,.22]),yaw(np.pi)@DOWN)
                self.ik(np.array([x,y,.044]),yaw(np.pi)@DOWN)
            return
        self.phase='approach'
        initial,R=pose(self.d.body('part'))
        self.start=initial
        grasp=initial+[0,0,.0086]
        yield from self.move(grasp+[0,0,.06],R@DOWN)
        clear=self.clearance()
        require(min(clear['margins'])>0,'insufficient entry margin')
        yield from self.move(grasp,R@DOWN,24)
        clear=self.clearance()
        self.metrics.update(approach=clear)
        require(min(clear['margins'])>0 and min(clear['bottom'])>0,'interference')
        if through=='B':
            return
        self.phase='grasp'
        yield from self.ramp(self.closure if self.skip_close else self.cfg['close'],15)
        self.metrics['grip']=dict(force=self.support.copy(),**self.clearance())
        require(min(self.support)>0,'no bilateral contact')
        self.offset,self.basis=self.relative()
        self.grip_offset,self.grip_basis=self.offset,self.basis
        self.held=True
        self.checkpoint='closed'
        yield from self.move(pads(self.d)+[0,0,self.cfg['lift']],R@DOWN,32)
        height=[]
        for _ in range(11):
            yield from self.hold(1)
            height.append(self.d.body('part').xpos[2]-initial[2])
            require(not self.table_contact and height[-1]>=.05,'lift failed')
        require(self.lift_ticks >= 250, 'lift not continuous')
        self.metrics['lift']=min(height)
        self.metrics['lift_ticks']=self.lift_ticks
        if through=='C':
            return
        self.phase = 'transport'
        yield from self.carry(self.inspect, np.eye(3), 32)
        p,A = pose(self.d.body('part'))
        self.metrics['inspect_entry'] = dict(position=norm(p-self.inspect),
                                             angle=np.rad2deg(norm(rotation(A.T))))
        require(self.metrics['inspect_entry']['position'] <= .01 and
                self.metrics['inspect_entry']['angle'] <= 5, 'inspect entry pose')
        if through == 'D':
            return
        self.phase = 'capture1'
        yield from self.capture(1, self.inspect)
        self.phase = 'rotate'
        for i in range(1,5):
            yield from self.carry(self.inspect, yaw(i*np.pi/4), 24)
            if i == 2:
                self.checkpoint = 'rotation_90'
        second_target = self.inspect + [0, self.second_offset, 0]
        if self.second_offset:
            yield from self.carry(second_target, yaw(np.pi), 14)
        self.phase = 'capture2'
        yield from self.capture(2, second_target)
        if through == 'E':
            return
        self.emit('handoff', dict(qpos=self.d.qpos, qvel=self.d.qvel, act=self.d.act,
                                  ctrl=self.d.ctrl, time=self.d.time, pad=pads(self.d),
                                  part=self.d.qpos[-7:]))
        choice = goal()
        require(choice in (0,1), 'invalid destination')
        self.goal_index = choice
        self.phase = 'sort'
        self.emit('command', dict(goal=choice, goal_source='EXPERT_CHECK'))
        yield from self.sort()

    def sort(self):
        x,y = self.cfg['bins'][self.goal_index]
        R = yaw(np.pi)
        # Use the measured pad-to-part relationship at the actual handoff.
        self.offset,self.basis = self.relative()
        yield from self.carry(np.array([x,y,.22]), R, 44)
        yield from self.carry(np.array([x,y,.036]), R, 36)
        self.checkpoint = 'before_release'
        self.held = False
        self.release = True
        yield from self.ramp(self.cfg['open'],16)
        self.checkpoint = 'after_release'
        p,A = pads(self.d),pose(self.d.site('flange'))[1]
        yield from self.move(p+[0,0,.14],A,32)
        yield from self.hold(11)
        self.metrics['placement'] = self.placement()
        self.metrics['placement']['stable_ticks'] = self.placed_ticks
        require(self.placed_ticks>=250, 'placement unstable or outside requested bin')

    def placement(self):
        p,R = pose(self.d.body('part'))
        x,y = self.cfg['bins'][self.goal_index]
        corners = p + self.corners@R.T
        max_xy = np.max(abs(corners[:,:2]-[x,y]))
        bottom, top = min(corners[:,2]), max(corners[:,2])
        linear,angular = norm(self.d.qvel[-6:-3]),norm(self.d.qvel[-3:])
        opening = gap(self.m,self.d)
        valid = bool(self.floor and max_xy < .10 and bottom >= .009 and top < .09
                     and opening>.045 and max(self.support)<=0 and linear<.01 and angular<.1)
        return dict(valid=valid, floor=self.floor, max_xy=max_xy, bottom=bottom,
                    top=top, linear=linear, angular=angular, opening=opening, center=p)

    def capture(self, face, target):
        stable = 0
        while True:
            yield from self.hold(1)
            if np.max(abs(self.d.qvel[:6])) > .03 or np.max(abs(self.d.qpos[:6]-self.q)) > .02:
                stable = 0
                continue
            stable += 1
            if stable >= 5 and self.capture_frame(face, target):
                return

    def phase_reason(self):
        return {
            'settle': 'episode initialized',
            'approach': 'opening ramp and initial settle completed',
            'grasp': 'aligned approach completed',
            'transport': 'lift hold completed',
            'capture1': 'first inspection waypoint reached',
            'rotate': 'first camera capture recorded',
            'capture2': 'rotation and final inspection waypoint completed',
            'sort': 'second capture recorded and destination command accepted',
        }[self.phase]

    def carry(self, p, R, n=14):
        # Maintain the measured initial pad-to-object transform.
        flange = R @ self.basis.T
        yield from self.move(p - flange @ self.offset, flange, n)
