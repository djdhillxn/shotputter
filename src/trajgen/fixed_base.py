"""Add a soft but stiff world fixture to the existing scene, retaining all joint addresses.

The XML is temporary; the source model and the optimization configs are never changed.
Only the pelvis and non-throwing joints are constrained. The shot remains a free body.
"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ..traj_opt import load_scene, scene_path


def active_names(model):
    names = [model.joint(int(j)).name for j in model.actuator_trnid[:, 0]]
    arm = np.array([i for i,n in enumerate(names) if n.startswith('right_') and
                    any(x in n for x in ('shoulder', 'elbow', 'wrist'))], dtype=int)
    fingers = np.array([i for i,n in enumerate(names) if n.startswith('R_')], dtype=int)
    if len(arm) != 7 or len(fingers) != 12 or len(names) != 51:
        raise ValueError('E0 requires the repository H1-2 (7 right-arm + 12 right-finger motors)')
    locked = np.array(sorted(set(range(len(names)))-set(arm)-set(fingers)), dtype=int)
    return names, arm, fingers, locked


def make_model(base, settings):
    path = Path(scene_path(base)).resolve()
    root = ET.parse(path).getroot()
    compiler = root.find('compiler')
    for attr in ('meshdir', 'texturedir', 'assetdir'):
        if compiler.get(attr):
            compiler.set(attr, str((path.parent/compiler.get(attr)).resolve()))
    equality = root.find('equality')
    if equality is None:
        equality = ET.SubElement(root, 'equality')
    common = dict(active='false', solref=f"{settings['fixture_solref_s']} 1", solimp='0.99 0.9999 0.001 0.5 2')
    ET.SubElement(equality, 'weld', name='e0_pelvis', body1='pelvis', **common)
    for motor in root.find('actuator').findall('motor'):
        name = motor.get('joint')
        if name.startswith('R_') or (name.startswith('right_') and any(x in name for x in ('shoulder','elbow','wrist'))):
            continue
        ET.SubElement(equality, 'joint', name='e0_'+name, joint1=name, polycoef='0 0 0 0 0', **common)
    cfg = deepcopy(base)
    with TemporaryDirectory(prefix='shotputter-e0-') as tmp:
        target = Path(tmp)/'scene.xml'
        ET.ElementTree(root).write(target, encoding='unicode')
        cfg['robot']['scene'] = str(target)
        return load_scene(cfg)


def activate_fixture(model, data, kin, names, locked):
    """Set equality reference at the initialized pose, not the MJCF default pose.

    MuJoCo weld data: anchor in body2 (world), anchor in body1 (pelvis),
    quaternion of body2 relative to body1, torque scale. Joint equality's
    constant is relative to the joint's qpos0. No state projection is used.
    """
    mujoco.mj_forward(model, data)
    w = model.equality('e0_pelvis').id
    p = data.xpos[kin.pelvis_id].copy()
    quat = data.xquat[kin.pelvis_id].copy()
    model.eq_data[w, :3] = p
    model.eq_data[w, 3:6] = 0
    model.eq_data[w, 6:10] = quat*np.array([1,-1,-1,-1])
    model.eq_data[w, 10] = 1.0
    ids = [w]
    for a in locked:
        j = model.equality('e0_'+names[a]).id
        adr = kin.act_qpos_adr[a]
        model.eq_data[j, :5] = [data.qpos[adr]-model.qpos0[adr],0,0,0,0]
        ids.append(j)
    data.eq_active[ids] = True
    model.eq_active0[ids] = True
    mujoco.mj_forward(model, data)
    is_eq = (data.efc_type[:data.nefc] == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY))
    rows = is_eq & np.isin(data.efc_id[:data.nefc], ids)
    if np.count_nonzero(rows) != 6+len(locked) or np.max(np.abs(data.efc_pos[:data.nefc][rows])) > 1e-6:
        raise RuntimeError('E0 fixture is not satisfied at initialization; refusing to step')
    return data.qpos.copy()


def fixture_drift(data, reference, kin, locked):
    q = data.qpos
    cos_half = np.clip(abs(float(q[3:7] @ reference[3:7])), 0, 1)
    return np.array([np.linalg.norm(q[:3]-reference[:3]), np.degrees(2*np.arccos(cos_half)),
                     np.max(np.abs(q[kin.act_qpos_adr[locked]]-reference[kin.act_qpos_adr[locked]]))])
