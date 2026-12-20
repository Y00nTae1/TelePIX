"""Evaluation-only measurements for the G2 physical demonstration."""
import itertools

import mujoco as mj
import numpy as np

from sim.expert import norm, pose, rotation, yaw


def optical_quality(env, face, target, stable_velocities):
    """Cast camera rays at pixel centers within the projected 12 mm face region."""
    m,d = env.m,env.d
    p,R = pose(d.body('part'))
    camera = m.camera('inspect').id
    eye = d.cam_xpos[camera]
    axes = d.cam_xmat[camera].reshape(3,3)
    f = 128 / np.tan(np.deg2rad(m.cam_fovy[camera])/2)
    sign = 1 if face == 1 else -1
    corners = np.array([[sign*.037,y,z] for y,z in
                        [(-.006,-.006),(.006,-.006),(.006,.006),(-.006,.006)]])
    xyz = (corners@R.T + p - eye)@axes
    xy = xyz[:,:2]/(-xyz[:,2:])*[f,-f]+128
    edges = np.roll(xy,-1,axis=0)-xy
    shortest = min(np.linalg.norm(edges,axis=1))
    low = np.floor(xy.min(0)).astype(int)
    high = np.ceil(xy.max(0)).astype(int)
    depth_low,depth_high = .0349,.0381
    pixels = visible = 0
    first_hit = {}
    groups = np.array([1,1,1,0,0,0],dtype=np.uint8)
    gid = np.empty(1,dtype=np.int32)
    for col,row in itertools.product(range(low[0],high[0]),range(low[1],high[1])):
        offset = [col+.5,row+.5] - xy
        cross = edges[:,0]*offset[:,1]-edges[:,1]*offset[:,0]
        if not ((cross >= 0).all() or (cross <= 0).all()):
            continue
        pixels += 1
        if 0 <= col < 256 and 0 <= row < 256:
            direction = axes@[(col+.5-128)/f,-(row+.5-128)/f,-1]
            depth = mj.mj_ray(m,d,eye,direction,groups,True,-1,gid)
            name = m.geom(int(gid[0])).name if gid[0]>=0 else 'background'
            first_hit[name] = first_hit.get(name,0)+1
            surface = sign*(R.T@(eye+depth*direction-p))[0]
            if name in ('core',f'boss{face}') and depth_low <= surface <= depth_high:
                visible += 1
    facing = (eye-p)/norm(eye-p)
    normal_error = np.rad2deg(np.arccos(np.clip(facing@(sign*R[:,0]),-1,1)))
    position = norm(p-target)
    angle = np.rad2deg(norm(rotation(yaw((face-1)*np.pi)@R.T)))
    linear, angular = np.max(stable_velocities,axis=0)
    rate = visible/pixels if pixels else 0.
    valid = bool(position <= .01 and angle <= 5 and normal_error <= 5
                 and linear < .01 and angular < .1 and shortest >= 10 and rate >= .8)
    return dict(face=face, valid=valid, position=position, angle=angle, normal=normal_error,
                linear=linear, angular=angular, pixels=pixels, visible=visible, rate=rate,
                shortest=shortest, first_hit=first_hit, projection=xy, pose=p, orientation=R)
