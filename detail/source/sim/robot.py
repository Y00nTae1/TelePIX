"""SI units, six absolute position targets and a normalized closure."""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from tools.prepare_assets import ASSETS, GEN

HOME = np.array([0.,.30,1.65,0.,np.pi-1.95,np.pi/2])
HAND = ASSETS/'hand/2f85.xml'


def model_xml(gripper=False):
    root = ET.parse(GEN/'a0912.xml').getroot()
    ET.SubElement(root,'option',integrator='implicitfast',timestep='0.002')
    visual=ET.SubElement(root,'visual')
    ET.SubElement(visual,'global',offwidth='768',offheight='768')
    ET.SubElement(visual,'headlight',ambient='.35 .35 .35',diffuse='.55 .55 .55')
    world=root.find('worldbody')
    ET.SubElement(world,'light',pos='1 -1 2',dir='-.4 .5 -1',directional='true')
    ET.SubElement(world,'camera',name='overview',pos='1.25 -1.55 1.2',
                  xyaxes='1.55 .9 0 -.9 1.55 4.2',fovy='40')
    for geom in world.iter('geom'):
        if geom.get('group')=='1':
            geom.set('rgba','.79 .84 .91 1')
        else:
            geom.set('group','3')
            geom.set('rgba','.85 .42 .1 .6')
    actuators=ET.SubElement(root,'actuator')
    for i,(joint,kp,kv) in enumerate(zip(world.iter('joint'),[950,1200,900,210,150,95],[96,120,75,14,10,5])):
        joint.set('armature','0.04')
        ET.SubElement(actuators,'position',joint=joint.get('name'),kp=str(kp),
                      kv=str(kv),ctrlrange=joint.get('range'),name=f'axis{i+1}')
    if gripper:
        world.find(".//body[@name='base']").set("name","arm_base_frame")
        hand=ET.parse(HAND).getroot()
        root.find('option').attrib.update(hand.find('option').attrib)
        for mesh in hand.findall('asset/mesh'):
            mesh.set('file','../assets/hand/assets/'+mesh.get('file'))
        root.find('asset').extend(hand.find('asset'))
        for tag in ('default','contact','tendon','equality'):
            root.append(hand.find(tag))
        actuators.extend(hand.find('actuator'))
        flange=world.find(".//body[@name='link_6']")
        flange.append(hand.find('worldbody/body'))
        ET.SubElement(flange,'site',name='flange',size='.002',group='4')
        ET.SubElement(flange,'site',name='tcp_nominal',pos='0 0 .1525',size='.002',group='4')
        ET.SubElement(world,'camera',name='detail',pos='.87 -.34 .34',
                      xyaxes='.38 .225 0 -.02 .04 .44',fovy='36')
    return root


def compile_model(root, name):
    path=GEN/(name+'.xml')
    ET.indent(root)
    ET.ElementTree(root).write(path,encoding='utf-8')
    return mj.MjModel.from_xml_path(str(path))


def reset(m,d,q=HOME):
    mj.mj_resetData(m,d)
    d.qpos[:6]=q
    if m.nu:
        d.ctrl[:6]=q
    mj.mj_forward(m,d)


def step(m,d,q,closure=0,n=25):
    if not (np.all(q>=m.jnt_range[:6,0]) and np.all(q<=m.jnt_range[:6,1]) and 0<=closure<=1):
        raise ValueError('target outside limits')
    if m.nu==7:
        d.ctrl[6]=255*closure
    for _ in range(n):
        # Smooth command changes below URDF speed limits and compensate gravity, Coriolis and centrifugal terms.
        d.ctrl[:6]+=np.clip(q-d.ctrl[:6],-.002,.002)
        d.qfrc_applied[:6]=d.qfrc_bias[:6]
        mj.mj_step(m,d)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise ArithmeticError('unstable step')
    mj.mj_forward(m,d)


def gap(m,d):
    return np.linalg.norm(d.geom('left_pad1').xpos-d.geom('right_pad1').xpos)-.008
