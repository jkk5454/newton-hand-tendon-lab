"""Represent the source model's reflected hinge inertia with native XPBD mimic constraints."""
import xml.etree.ElementTree as ET

import numpy as np


def add_reflected_rotors(tree, source, names):
    root=tree.find("worldbody/body[@name='base_Link']")
    if root is None or root.find('joint') is not None or root.find('freejoint') is not None:
        raise ValueError('The reflected-inertia carriers require a fixed forearm base')
    inertia=np.array([source.dof_armature[int(source.joint(name).dofadr.item())] for name in names])
    if not np.isfinite(inertia).all() or np.any(inertia<=0):
        raise ValueError('Expected positive finite reflected inertia for every selected hand hinge')
    for name,value in zip(names,inertia,strict=True):
        body=ET.SubElement(root,'body',name='rotor_'+name)
        # These grounded, collision-free rotors spin about their own COM. Only the axial
        # inertia enters the reduced dynamics under the one-to-one angular constraint.
        ET.SubElement(body,'inertial',pos='0 0 0',mass='0.01',diaginertia=' '.join([str(value)]*3))
        ET.SubElement(body,'joint',name='rotor_axis_'+name,type='hinge',axis='0 0 1',
                      limited='false',armature='0',damping='0',frictionloss='0')
    return inertia


def couple_reflected_rotors(builder,names):
    joints={label.rsplit('/',1)[-1]:i for i,label in enumerate(builder.joint_label)}
    for name in names:
        builder.set_joint_mimic(joints['rotor_axis_'+name],joints[name])
