"""Create a portable MJCF for the optional Isaac Sim 4.5 importer."""
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from wheelleg import env


def prepare(directory):
  directory.mkdir(exist_ok=True, parents=True)
  meshes = directory / 'meshes'
  meshes.mkdir(exist_ok=True)
  os.environ['WL_CONTINUOUS_HIPS'] = '1'
  spec = env._spec()
  for i, geom in enumerate(spec.geoms):
    if not geom.name:
      geom.name = f'geom_{i}'
  root = ET.fromstring(spec.to_xml())
  root.find('compiler').set('meshdir', 'meshes')
  assets = Path(env.MJCF).parent
  sources = {p.name: p for p in assets.rglob('*.STL')}
  for mesh in root.findall('./asset/mesh[@file]'):
    name = Path(mesh.get('file')).name
    shutil.copyfile(sources[name], meshes / name)
    mesh.set('file', name)
  xml = directory / 'robot.xml'
  ET.ElementTree(root).write(xml, encoding='utf-8')
  print(f'Prepared {xml} with {len(root.findall(".//equality/connect"))} closed loops.')


if __name__ == '__main__':
  prepare(Path(__file__).resolve().parents[1] / 'out' / 'isaac')
