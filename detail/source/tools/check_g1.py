"""G1 physical commissioning. Run from the repository root."""
import argparse
import json
import platform
from pathlib import Path
import sys

import glfw
import mujoco as mj
import numpy as np
from PIL import Image


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def render(m, d, camera, path, size=512):
    mj.mj_forward(m, d)
    with mj.Renderer(m, height=size, width=size) as renderer:
        renderer.update_scene(d, camera=camera)
        rgb = renderer.render()
        check(rgb.std() > 2, 'flat RGB')
        Image.fromarray(rgb).save(path)


def runtime(out):
    print(platform.platform(), sys.version, mj.__version__, np.__version__)
    m = mj.MjModel.from_xml_string("""
    <mujoco><visual><global offwidth="512" offheight="512"/></visual><worldbody>
    <light pos="0 0 1"/>
    <camera name="probe" pos=".35 -.5 .35" xyaxes=".5 .35 0 -.35 .5 1.3"/>
    <geom type="plane" size="1 1 .01" rgba=".25 .36 .48 1"/>
    <body pos="0 0 .3"><freejoint/><geom type="box" size=".06 .04 .035" rgba=".95 .56 .07 1"/></body>
    </worldbody></mujoco>""")
    d = mj.MjData(m)
    render(m,d,'probe',out/'start.png')
    mj.mj_step(m,d,nstep=50)
    print(d.time, d.qpos, d.qvel)
    check(.21 < d.qpos[2] < .3 and d.qvel[2]<0,'gravity')
    mj.mj_step(m,d,nstep=450)
    render(m,d,'probe',out/'end.png')
    print(d.time,d.qpos,d.ncon,d.warning.number)
    check(abs(d.time-1)<1e-8 and abs(d.qpos[2]-.035)<.001 and d.ncon and not d.warning.number.any(),'contact')
    check(glfw.init(),'GLFW')
    w = glfw.create_window(512,512,'G1 runtime',None,None)
    check(w,'desktop window')
    glfw.make_context_current(w)
    from OpenGL import GL
    print(GL.glGetString(GL.GL_VENDOR),GL.glGetString(GL.GL_RENDERER))
    ctx=mj.MjrContext(m,100)
    scene=mj.MjvScene(m, maxgeom=100)
    camera=mj.MjvCamera()
    camera.type=mj.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid=0
    mj.mjv_updateScene(m,d,mj.MjvOption(),None,camera,mj.mjtCatBit.mjCAT_ALL,scene)
    mj.mjr_render(mj.MjrRect(0,0,512,512),scene,ctx)
    glfw.swap_buffers(w)
    glfw.poll_events()
    ctx.free()
    glfw.destroy_window(w)
    glfw.terminate()


from sim.robot import HOME, HAND, step, reset, model_xml, compile_model, gap
from tools.prepare_assets import ASSETS, GEN
import xml.etree.ElementTree as ET


def rot(axis,angle):
    q=np.empty(4)
    r=np.empty(9)
    mj.mju_axisAngle2Quat(q,np.eye(3)[axis],angle)
    mj.mju_quat2Mat(r,q)
    return r.reshape(3,3)


def arm(out):
    source=ET.parse(ASSETS/'arm/dsr_description2/urdf/a0912.urdf')
    m=mj.MjModel.from_xml_path(str(GEN/'a0912.xml'))
    d=mj.MjData(m)
    check(m.nq==6 and m.ngeom==28,'arm structure')
    for q in (np.zeros(6),HOME,HOME+.13):
        reset(m,d,q)
        R=np.eye(3)
        p=np.zeros(3)
        for i,node in enumerate(source.findall("joint[@type='revolute']")):
            orig=node.find('origin')
            p+=R@np.fromstring(orig.get('xyz'),sep=' ')
            x,y,z=np.fromstring(orig.get('rpy'),sep=' ')
            R=R@rot(2,z)@rot(1,y)@rot(0,x)@rot(2,q[i])
            b=m.body(f'link_{i+1}')
            actual=d.body(b.name)
            lim=node.find('limit')
            np.testing.assert_allclose(m.jnt_range[i],[float(lim.get(k)) for k in ['lower','upper']])
            np.testing.assert_allclose(m.jnt_axis[i],[0,0,1])
            inert=source.find(f"link[@name='{b.name}']/inertial")
            np.testing.assert_allclose(b.mass,float(inert.find('mass').get('value')))
            A=inert.find('inertia')
            mat=np.array([[float(A.get('i'+''.join(sorted([i,j])))) for i in 'xyz'] for j in 'xyz'])
            np.testing.assert_allclose(sorted(b.inertia),np.linalg.eigvalsh(mat),atol=1e-5,rtol=.0001)
            delta=np.linalg.norm(p-actual.xpos)
            angle=np.arccos(np.clip((np.trace(R.T@actual.xmat.reshape(3,3))-1)/2,-1,1))
            print(b.name,delta,angle,b.mass,b.inertia)
            check(delta<.001 and angle<np.deg2rad(.5),'FK discrepancy')
    drive(compile_model(model_xml(),'actuated'),out,'arm')


def drive(m,out,name):
    d=mj.MjData(m)
    reset(m,d)
    render(m,d,'overview',out/(name+'.png'))
    for i in range(6):
        for sign in (-1,1):
            reset(m,d)
            q=HOME.copy()
            q[i]+=sign*.05
            step(m,d,q,n=1000)
            print(i,sign,d.qpos[:6],d.ncon,d.time)
            check(np.max(abs(d.qpos[:6]-q))<.01,'target tracking')
    try:
        step(m,d,HOME+10)
    except ValueError:
        print('out of range rejected')
    else:
        raise AssertionError('unsafe command')

def hand_params(m):
    fields=['eq_data','eq_solref','eq_solimp','eq_type','wrap_prm']
    a=m.actuator('fingers_actuator')
    values={k:getattr(m,k).tolist() for k in fields}
    values.update({k:getattr(a,k).tolist() for k in
                   ('ctrlrange','forcerange','gainprm','biasprm','trntype')})
    values.update(cone=int(m.opt.cone),impratio=m.opt.impratio,
                  tendon=m.tendon(m.actuator_trnid[a.id,0]).name,
                  drivers=[m.joint(i).name for i in m.wrap_objid])
    for side in ('left','right'):
        for n in ('1','2'):
            g=m.geom(side+'_pad'+n)
            values[g.name]=[g.friction.tolist(),int(m.geom_priority[g.id]),g.size.tolist()]
    return values


def limits():
    m=mj.MjModel.from_xml_path(str(GEN/'actuated.xml'))
    d=mj.MjData(m)
    m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
    for i in range(6):
        for sign in (-1,1):
            edge=m.jnt_range[i,int(sign>0)]
            q=HOME.copy()
            q[i]=edge-sign*.0001
            reset(m,d,q)
            d.qvel[i]=sign*.25
            active=False
            peak=0
            for _ in range(100):
                step(m,d,q,n=1)
                active |= bool(np.any((d.efc_type==mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)&(d.efc_id==i)))
                peak=max(peak,sign*(d.qpos[i]-edge))
            q[i]-=sign*.08
            step(m,d,q,n=1000)
            print('limit',i+1,edge,peak,active,d.qpos[i])
            check(active and sign*(d.qpos[i]-edge)<0,'limit constraint')


def robot(out):
    compile_model(model_xml(),'actuated')
    limits()
    m=compile_model(model_xml(True),'robot')
    original=hand_params(mj.MjModel.from_xml_path(str(HAND)))
    integrated=hand_params(m)
    print('original',json.dumps(original),'integrated',json.dumps(integrated))
    np.testing.assert_allclose(original.pop('eq_data'),integrated.pop('eq_data'),rtol=0,atol=1e-14)
    check(original==integrated,'gripper parameter mismatch')
    drive(m,out,'robot')
    d=mj.MjData(m)
    reset(m,d)
    gaps=[]
    for c,name in zip([0,.5,1,0],['open','half','closed','reopened']):
        step(m,d,HOME,c,500)
        gaps.append(float(gap(m,d)))
        print(name,gaps[-1],d.ncon,d.qpos[:6])
        render(m,d,'detail',out/(name+'.png'))
    check(gaps[0]>gaps[1]>.04>gaps[2] and abs(gaps[3]-gaps[0])<.001,'opening')
    q=np.array([0,.5,1.908,0,np.pi-2.408,np.pi/2])
    reset(m,d,q)
    step(m,d,q,.51,500)
    print('candidate',q,gap(m,d),d.site('flange').xpos)
    for side in ('left','right'):
        bottom=[]
        for n in ('1','2'):
            g=d.geom(side+'_pad'+n)
            z=g.xpos[2]-abs(g.xmat.reshape(3,3)[2])@m.geom_size[g.id]
            print(side,n,g.xpos,'bottom_mm',1000*z)
            bottom.append(z)
        check(0<min(bottom)<.036,'table clearance')

from sim.scene import scene


def physics(out):
    for variant in range(3):
        m=scene(variant=variant)
        d=mj.MjData(m)
        for x,y,yaw in [(.55,0,0)]+[(x,y,a) for x in (.45,.65) for y in (-.12,.12)
                                     for a in (-15,15)]+[(.5,.32,0),(.5,-.32,0)]:
            reset(m,d)
            a=np.deg2rad(yaw)/2
            d.qpos[-7:]=x,y,.068+(abs(y)>.3)*.01,np.cos(a),0,0,np.sin(a)
            mj.mj_forward(m,d)
            step(m,d,HOME,n=25)
            check(d.qvel[-4]<0 and d.qpos[-5]<.068+(abs(y)>.3)*.01,'free fall')
            step(m,d,HOME,n=350)
            expected=('afloor' if y>0 else 'bfloor') if abs(y)>.3 else 'table'
            for _ in range(5):
                step(m,d,HOME)
                contacts=[(m.geom(c.geom1).name,m.geom(c.geom2).name,c.dist,c.friction[0])
                          for c in d.contact]
                check(any(expected in pair for pair in contacts),str(contacts))
                check(np.linalg.norm(d.qvel[-6:])<.01 and min(c.dist for c in d.contact)>-.001,'settle')
            print(variant,x,y,yaw,d.time,d.qpos[-7:],contacts[:1])
            if y==0:
                render(m,d,'overview',out/f'overview{variant}.png')
                render(m,d,'work',out/f'work{variant}.png')
            if abs(y)>.3:
                d.qvel[-6]=1.4
                wall=expected[0]+'x1'
                for _ in range(100):
                    step(m,d,HOME,n=1)
                    if any(m.geom(wall).id in c.geom for c in d.contact):
                        break
                else:
                    raise AssertionError(wall)
                print('wall hit',wall,d.time,d.qpos[-7:])

    q=np.array([0,.5,1.908,0,np.pi-2.408,np.pi/2])
    reset(m,d,q)
    d.qpos[-7:-4]=[.61383,.03880,.0181]
    mj.mj_forward(m,d)
    step(m,d,q,.51,500)
    check(all(m.geom('table').id in c.geom for c in d.contact),'interference')
    print('static part',d.qpos[-7:],gap(m,d))
    pad_geometry(m,d)
    render(m,d,'clearance',out/'static.png')
    with mj.Renderer(m,512,512) as renderer:
        opt=mj.MjvOption()
        opt.geomgroup[:]=[1,0,0,1,0,0]
        renderer.update_scene(d,camera='clearance',scene_option=opt)
        Image.fromarray(renderer.render()).save(out/'collision.png')


def pad_geometry(m,d):
    centers=[]
    for side in ('left','right'):
        pads=[d.geom(side+'_pad'+n) for n in ('1','2')]
        centers.append(np.mean([p.xpos for p in pads],axis=0))
        bottom=min(p.xpos[2]-abs(p.xmat.reshape(3,3)[2])@m.geom_size[p.id] for p in pads)
        print(side,'z_mm',1000*bottom)
        check(bottom>0,'pad below table')
    tcp=np.mean(centers,axis=0)
    delta=centers[1]-centers[0]
    print('pad TCP',tcp,'nominal',d.site('tcp_nominal').xpos,
          'delta_mm',(tcp-d.site('tcp_nominal').xpos)*1000,
          'approach',d.site('flange').xmat.reshape(3,3)[:,2],
          'L to R',delta/np.linalg.norm(delta))

from sim.env import Environment


def camera(out):
    import random
    blind=out/'blind'
    blind.mkdir(exist_ok=True)
    samples={}
    for i in range(3):
        for reverse in [False,True]:
            env=Environment('configs/g1.json',out,i,True,reverse)
            for _ in range(20):
                env.advance()
            d,m=env.d,env.m
            frames=env.images()
            env.record(frames,save=True)
            print(i,reverse,'pose',d.qpos[-7:],'contact',d.ncon,gap(m,d))
            pad_geometry(m,d)
            check(all(m.geom('stand').id in c.geom for c in d.contact) and d.ncon,'unexpected contact')
            samples[i,reverse]=frames[1]
            rr=env.renderer
            rr.enable_depth_rendering()
            rr.update_scene(d,camera='inspect')
            depth=rr.render()
            rr.disable_depth_rendering()
            visible=np.mean((depth[121:135,121:135]>.298)&(depth[121:135,121:135]<.308))
            print('fixed ROI visible',visible,'view cos',abs(d.body('part').xmat[0]),
                  'projected_px',.012*128/np.tan(np.deg2rad(17.5))/.305)
            check(visible>.95,'occluded central ROI')
            if not i:
                render(m,d,'overview',out/f'static_{int(reverse)}.png')
                # Deliberate static boundary and occlusion diagnostics, never policy input.
                for name,delta in [('edge',.095),('blocked',.027)]:
                    d.qpos[-7]=env.cfg['inspect_target'][0]-.09
                    d.qpos[-6]=env.cfg['inspect_target'][1]+delta
                    mj.mj_forward(m,d)
                    render(m,d,'inspect',out/f'{name}_{int(reverse)}.png',256)
            env.close()
    pairs=list(samples)
    random.SystemRandom().shuffle(pairs)
    for j,pair in enumerate(pairs):
        Image.fromarray(samples[pair]).save(blind/f'{j+1}.png')
    (out/'key.json').write_text(json.dumps(pairs),encoding='utf8')
    for reverse in [False,True]:
        ref=samples[0,reverse].astype(float)
        for i in [1,2]:
            diff=abs(samples[i,reverse]-ref)
            print(reverse,i,diff.max(),diff[115:141,115:141].mean(),(diff>5).sum())


            if i==1+int(reverse):
                check(diff[115:141,115:141].mean()>1,'no RGB distinction')
            else:
                check(diff.max()<=2,'hidden face visible')
    env=Environment('configs/g1.json',out)
    starts=[]
    for seed in (10,11,10):
        env.initialize(seed)
        env.advance()
        frames=env.images()
        starts.append((env.d.qpos.copy(),frames[0]))
        env.record(frames,save=True)
    for idx,tolerance in [(0,0),(1,1)]:
        same=np.max(abs(starts[0][idx].astype(float)-starts[2][idx]))
        changed=np.max(abs(starts[0][idx].astype(float)-starts[1][idx]))
        print('replay max delta, changed seed max delta',same,changed)
        check(same<=tolerance<changed,'seed replay')
    try:
        env.renderer.update_scene(env.d,camera='missing')
    except ValueError as exc:
        print('unknown camera rejected',exc)
    else:
        raise AssertionError('unknown camera')
    env.close()

def integrated(out):
    for test in (runtime,arm,robot,physics,camera):
        target=out/test.__name__
        target.mkdir(exist_ok=True)
        test(target)
        print('PASS',test.__name__)
    try:
        mj.MjModel.from_xml_string('<mujoco><asset><mesh file="g1_missing_mesh.stl"/></asset></mujoco>')
    except ValueError as error:
        print('asset rejected',error)
        check('g1_missing_mesh.stl' in str(error),'wrong rejection')
    else:
        raise AssertionError('missing asset accepted')

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['runtime','arm','robot','physics','camera','all'])
    parser.add_argument('--out',type=Path,default=Path('artifacts/g1/check'))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    (integrated if args.stage=='all' else globals()[args.stage])(args.out)
