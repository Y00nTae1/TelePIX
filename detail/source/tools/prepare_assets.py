"""Fetch pinned upstream inputs and compile the simulation model."""
import argparse
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import xml.etree.ElementTree as ET

ROOT = Path('artifacts/g1')
ASSETS = ROOT/'assets'
GEN = ROOT/'generated'
SOURCES = Path('assets/sources.json')


def verify():
    spec = json.loads(SOURCES.read_text(encoding='utf-8'))

    def fetch(item):
        name, digest = item
        path = ASSETS/name
        if not path.exists():
            provider, suffix = name.split('/', 1)
            data = urlopen(spec['base'][provider]+suffix,timeout=60).read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(name)
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
        print(name, digest)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, spec['sha256'].items()))


def build():
    import mujoco as mj
    import numpy as np
    import trimesh

    GEN.mkdir(parents=True, exist_ok=True)
    ur = ET.parse(ASSETS/'arm/dsr_description2/urdf/a0912.urdf')
    settings = ET.SubElement(ur.getroot(),'mujoco')
    ET.SubElement(settings,'compiler',discardvisual='false',strippath='false',fusestatic='false')
    for node in ur.iter('mesh'):
        p = ASSETS/'arm'/node.get('filename').removeprefix('package://')
        mesh = trimesh.load_scene(p).to_geometry()
        name = p.parent.name+'_'+p.stem+'.stl'
        mesh.export(GEN/name)
        bounds = trimesh.load(GEN/name).bounds
        np.testing.assert_allclose(mesh.bounds,bounds,atol=.0001)
        print(name,'m',bounds*.001)
        node.set('filename',name)
    path = GEN/'arm.urdf'
    ur.write(path,encoding='utf-8')
    m=mj.MjModel.from_xml_path(str(path))
    mj.mj_saveLastXML(str(GEN/'a0912.xml'),m)
    print(m.nq,m.ngeom)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--build',action='store_true')
    args = parser.parse_args()
    verify()
    if args.build:
        build()
