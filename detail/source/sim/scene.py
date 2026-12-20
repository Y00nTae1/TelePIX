"""Fixed cameras and two opposite recessed inspection faces."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from sim.robot import model_xml, compile_model


def vec(v):
    return ' '.join(map(str,v))


def scene(config='configs/g1.json',variant=0,inspect=False):
    cfg=json.loads(Path(config).read_text(encoding='utf8'))
    root=model_xml(True)
    world=root.find('worldbody')
    ET.SubElement(world,'camera',name='clearance',pos='.85 -.08 .065',
                  xyaxes='.12 .236 0 -.03 .015 .26',fovy='26')
    root.find('visual/headlight').set('diffuse','.16 .16 .16')
    root.find('visual/headlight').set('ambient','.22 .22 .22')
    ET.SubElement(root.find('visual'),'quality',shadowsize='4096')
    world.find('light').set('diffuse','.25 .25 .25')
    ET.SubElement(world,'light',pos='1.3 -.55 .8',dir='-.65 1 -.8',directional='true',
                  diffuse='.7 .7 .7',specular='.04 .04 .04',castshadow='true')

    def box(parent,name,pos,size,color):
        ET.SubElement(parent,'geom',type='box',name=name,pos=vec(pos),size=vec(np.array(size)/2),
                      friction=f"{cfg['friction']} .005 .0001",rgba=color+' 1')

    box(world,'table',[.45,0,-.03],[1.2,1,.06],'.29 .37 .43')
    for label,y,color in [('a',.32,'.13 .49 .43'),('b',-.32,'.76 .34 .16')]:
        box(world,label+'floor',[.5,y,.005],[.22,.22,.01],color)
        for side in (-1,1):
            box(world,label+'x'+str(side),[.5+.105*side,y,.05],[.01,.22,.08],color)
            box(world,label+'y'+str(side),[.5,y+.105*side,.05],[.20,.01,.08],color)
    x,y,z=cfg['inspect_target']
    if inspect:
        box(world,'stand',[x,y,(z-.018)/2],[.065,.06,z-.018],'.27 .31 .34')
    ET.SubElement(world,'camera',name='work',pos='.55 -.85 1.1',xyaxes='1 0 0 0 1 .85',
                  fovy=str(cfg['work_fovy']))
    ET.SubElement(world,'camera',name='inspect',pos=vec([x+.04+cfg['camera_distance'],y,z]),
                  xyaxes='0 1 0 0 0 1',fovy=str(cfg['inspect_fovy']))
    obj=ET.SubElement(world,'body',name='part',pos='.55 0 .068')
    ET.SubElement(obj,'freejoint')
    I=cfg['mass']/12*np.array([.04**2+.036**2,.08**2+.036**2,.08**2+.04**2])
    ET.SubElement(obj,'inertial',pos='0 0 0',mass=str(cfg['mass']),diaginertia=vec(I))
    paint='.72 .58 .34'
    box(obj,'core',[0]*3,[.07,.04,.036],paint)
    for face,sign in enumerate((1,-1),1):
        for k in (-1,1):
            box(obj,f'{face}u{k}',[.0375*sign,.016*k,0],[.005,.008,.036],paint)
            box(obj,f'{face}v{k}',[.0375*sign,0,.015*k],[.005,.024,.006],paint)
        if face!=variant:
            box(obj,f'boss{face}',[.0365*sign,0,0],[.003,.012,.012],paint)
    return compile_model(root,f'scene_{variant}_{int(inspect)}')
