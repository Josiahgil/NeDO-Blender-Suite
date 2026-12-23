import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)

MODULES = (
    ('CLOTH', 'Fabric', 'NeDO cloth, stitching and tearing', 'MOD_CLOTH', 0),
    ('SOFT_BODY', 'Soft body', 'NeDO volumetric deformation', 'MOD_SOFT', 1),
    ('RIGID_BODY', 'Rigid', 'Rigid meshes, joints and obstacles', 'RIGID_BODY', 2),
    ('MPM', 'Particles', 'MLS-MPM material points', 'MOD_FLUIDSIM', 3),
    ('FRACTURE', 'Fracture', 'Strain failure and debris', 'MOD_EXPLODE', 4),
)
KINDS = ('CLOTH','SOFT_BODY','RIGID_BODY','MPM','FRACTURE')


def options(names):
    return [(x,x.replace('_',' ').title(),"") for x in names]


class World(bpy.types.PropertyGroup):
    module: EnumProperty(name='Module', items=MODULES)
    graph: PointerProperty(type=bpy.types.NodeTree)
    grab_radius: FloatProperty(name="Grab radius", default=.32, min=.001, soft_max=2, subtype='DISTANCE')
    grab_strength: FloatProperty(name="Grab strength", default=1500, min=1, soft_max=5000, max=50000)
    autoplay: BoolProperty(name="Simulate on Timeline Play",default=True)
    pull: FloatProperty(name="Pull to 3D Cursor",min=0,max=100,description="Attract free points to the cursor during preview")
    overlay: BoolProperty(name="Show strain colors")
    gravity: FloatVectorProperty(default=(0,0,-9.81))
    substeps: IntProperty(name="Substeps",default=3,min=1,max=256)
    preview: IntProperty(name="Preview iterations",default=4,min=1,max=256)
    iterations: IntProperty(name="Bake iterations",default=20,min=1,max=512)
    passes: IntProperty(name="Coupling passes",default=3,min=1,max=64)
    limit: FloatProperty(name="Speed limit",default=100,min=.01)
    saved_cache: StringProperty(name="Run folder", subtype='DIR_PATH')
    cache: StringProperty(name="Cache",subtype='DIR_PATH')
    device: EnumProperty(name="Compute", items=[
        ('AUTO', 'Auto', 'Prefer CUDA and allow CPU fallback'),
        ('CUDA', 'CUDA', 'Require a working CUDA device or stop with the reason'),
        ('CPU', 'CPU', 'Use the portable NumPy backend')], default='AUTO')


class Assignment(bpy.types.PropertyGroup):
    original: PointerProperty(type=bpy.types.Object)
    original_kind: StringProperty(default='OFF')
    original_hidden: BoolProperty()
    original_render: BoolProperty()
    damping: FloatProperty(name="Damping", default=0, min=0, soft_max=5, description="Velocity decay per second")
    debris: BoolProperty(name="Crumble to MPM",description="Turn all points into particles on the first crack")
    fixed: BoolProperty(name="Fixed in place")
    kind: EnumProperty(name="Solver",items=options(('OFF',)+KINDS))
    mass: FloatProperty(name="Mass per point",default=.1,min=.00001)
    elastic: FloatProperty(name="Stiffness",default=1000,min=0)
    radius: FloatProperty(name="Contact radius",default=.03,min=.00001)
    plastic: FloatProperty(name="Plastic flow",min=0,max=1)
    threshold: FloatProperty(name="Break strain (0 off)",min=0)
    material: EnumProperty(items=options(('SNOW','SAND','MUD')))
    constraint: EnumProperty(name="Joint",items=options(('STITCH','DISTANCE','BALL','HINGE','SLIDER','WELD')))
    axis: FloatVectorProperty(name="World axis",default=(0,0,1),subtype='DIRECTION')
    collide: BoolProperty(name="Collide with joint target",default=True)
    motion: BoolProperty(name="Animate pins / fixed mesh",description="Sample world transforms across the timeline at launch")
    soft_pin: FloatProperty(name="Pin spring (0 locks)",min=0)
    bend: FloatProperty(name="Bend springs",min=0)
    pressure: FloatProperty(name="Pressure stiffness",min=0)
    inflation: FloatProperty(name="Target volume ratio",default=1.,min=.01)
    spin: FloatVectorProperty(name="Spin (rad/s)",subtype='XYZ')
    joint: PointerProperty(name="Attach to",type=bpy.types.Object)
    anchor: IntProperty(name="Anchor vertex",min=0)
    for key in ('pin','mass','stiffness','fracture'):
        __annotations__[key+'_group'] = StringProperty(name=key.title(),default=key)
    for key in KINDS:
        __annotations__['link_'+key] = BoolProperty(name=key.replace('_',' ').title(),default=True)
        __annotations__['gain_'+key] = FloatProperty(name="Gain",default=1,min=0,max=1)
