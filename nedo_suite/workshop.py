"""Mesh-first setup, shared by the sidebar and the physics graph."""
import bpy
import numpy as np
from . import bridge, operators
from .properties import KINDS, MODULES

LABELS = {key:label for key,label,*_ in MODULES}
ICONS = {key:icon for key,_,_,icon,_ in MODULES}
PRESETS = {
    'CLOTH': {
        'Silk': dict(elastic=210., bend=.03, damping=.45, mass=.007),
        'Cotton': dict(elastic=500., bend=2., damping=.85, mass=.022),
        'Canvas': dict(elastic=1900., bend=18., damping=1.2, mass=.06),
    },
    'SOFT_BODY': {
        'Gel': dict(elastic=75., damping=1.4, plastic=0.),
        'Rubber': dict(elastic=900., damping=.45, plastic=0.),
        'Clay': dict(elastic=350., damping=2., plastic=.25),
    },
    'RIGID_BODY': {
        'Light': dict(mass=.02, damping=.1),
        'Heavy': dict(mass=.8, damping=.1),
        'Damped': dict(mass=.2, damping=2.),
    },
    'MPM': {
        'Snow': dict(material='SNOW', elastic=250., damping=.25),
        'Sand': dict(material='SAND', elastic=400., damping=.15),
        'Mud': dict(material='MUD', elastic=130., damping=2.),
    },
    'FRACTURE': {
        'Fragile': dict(elastic=450., threshold=.035, plastic=0.),
        'Brittle': dict(elastic=900., threshold=.1, plastic=0.),
        'Ductile': dict(elastic=1200., threshold=.24, plastic=.04),
    }
}


def assign(obj, kind):
    if obj.type != 'MESH' or obj.library or obj.mode != 'OBJECT' or not obj.data.vertices:
        raise ValueError(f"Use a local, nonempty mesh in Object Mode for {obj.name}")
    p = obj.nedo
    p.kind = kind
    if kind == 'FRACTURE' and not p.threshold:
        p.threshold = .1
    if kind in ('CLOTH', 'SOFT_BODY') and not obj.vertex_groups.get(p.pin_group):
        if obj.vertex_groups.get('Workshop pins'):
            p.pin_group = 'Workshop pins'


def fill_volume(mesh, matrix, resolution):
    """Sample an evaluated surface using even/odd ray intersections in world space."""
    import bmesh
    from mathutils.bvhtree import BVHTree
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        if not bm.faces or any(not e.is_manifold for e in bm.edges):
            raise ValueError("Fill Volume needs a closed manifold surface")
        bm.transform(matrix)
        tree = BVHTree.FromBMesh(bm)
        coords = np.array([v.co[:] for v in bm.verts])
    finally:
        bm.free()
    lo, hi = coords.min(0), coords.max(0)
    span = hi-lo
    if min(span) <= 1e-6:
        raise ValueError("Fill Volume needs a solid with nonzero thickness")
    h = max(span)/resolution
    dims = np.maximum(1, np.floor(span/h + 1e-6).astype(int))
    axes = [(np.arange(n)-(n-1)*.5)*h + mid for n,mid in zip(dims, (lo+hi)*.5)]
    # Offset the ray slightly to avoid coincident triangle edges on regular grids.
    eps = max(1e-5*h, 1e-6*abs(coords).max())
    points = []
    for x in axes[0]:
        for y in axes[1]:
            z = lo[2]-h
            hits = []
            while z <= hi[2]:
                hit = tree.ray_cast((x+eps, y-eps*1.6, z), (0,0,1))[0]
                if hit is None:
                    break
                hits.append(hit.z)
                if len(hits)>256 or hit.z+eps<=z:
                    raise ValueError("Complex or overlapping surface. Simplify before filling")
                z = hit.z+eps
            for start, end in zip(hits[::2],hits[1::2]):
                points.extend((x,y,z) for z in axes[2] if start<z<end)
    if not points:
        raise ValueError("No interior samples. Increase resolution or repair the surface")
    inv = np.linalg.inv(np.array(matrix))
    local = np.asarray(points)@inv[:3,:3].T+inv[:3,3]
    mesh.clear_geometry()
    mesh.from_pydata(local.tolist(), [], [])
    return h


def retarget(scene, old, new):
    graph = scene.nedo.graph
    if graph and graph.bl_idname == 'NEDOPhysicsTree':
        for node in graph.nodes:
            if node.bl_idname == 'NEDOMeshNode' and node.target == old:
                node.target = new


def evaluated_copy(context, src, cuts, resolution=0):
    """Freeze a user-chosen evaluated surface without applying its modifier stack."""
    import bmesh
    deps = context.evaluated_depsgraph_get()
    evaluated = src.evaluated_get(deps)
    mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=deps)
    try:
        if not mesh or not mesh.vertices:
            raise ValueError("No evaluated mesh. Realize geometry instances first")
        if resolution:
            spacing = fill_volume(mesh, evaluated.matrix_world, resolution)
        elif cuts:
            if (len(mesh.polygons)+len(mesh.edges))*(cuts+1)**2 > 2000000:
                raise ValueError("Choose fewer subdivision cuts")
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=cuts, use_grid_fill=True)
                bm.to_mesh(mesh)
            finally:
                bm.free()
        mesh.update()
    except Exception:
        if mesh:
            bpy.data.meshes.remove(mesh)
        raise
    obj = bpy.data.objects.new(src.name+' • Simulation', mesh)
    context.collection.objects.link(obj)
    obj.matrix_world = evaluated.matrix_world.copy()
    obj.color = src.color
    if resolution:
        obj.nedo.radius = spacing*.5
        obj.nedo.material = src.nedo.material
        if src.nedo.kind == 'MPM':
            for key in ('mass', 'elastic', 'damping'):
                setattr(obj.nedo, key, getattr(src.nedo, key))
    # A Mesh copy may already contain vertex group definitions.
    for group in (() if resolution else src.vertex_groups):
        if group.name not in obj.vertex_groups:
            obj.vertex_groups.new(name=group.name)
    if not src.library:
        obj.nedo.original = src
        obj.nedo.original_render = src.hide_render
        obj.nedo.original_hidden = src.hide_get()
        obj.nedo.original_kind = src.nedo.kind
        src.nedo.kind = 'OFF'
        src.hide_render = True
        src.hide_set(True)
        retarget(context.scene, src, obj)
    for other in context.selected_objects:
        other.select_set(False)
    context.view_layer.objects.active = obj
    obj.select_set(True)
    return obj


def pin_boundary(obj, boundary):
    if obj.data.users > 1:
        raise ValueError("Use a simulation copy for linked mesh data")
    if boundary == 'FREE':
        obj.nedo.pin_group = ''
        return
    coords = bridge.read(obj.data.vertices,'co',3)
    axis = 'XYZ'.index(boundary[-1])
    values = coords[:,axis]
    span = float(np.ptp(values))
    if span < 1e-8:
        raise ValueError("That local axis is flat. Choose another axis")
    extremes = values.max() if boundary[0]=='+' else values.min()
    ids = np.flatnonzero(abs(values-extremes)<=span*.015).tolist()
    name = obj.get('_nedo_boundary_group', '')
    group = obj.vertex_groups.get(name) if name else None
    if not group:
        group = obj.vertex_groups.new(name='NEDO boundary')
        obj['_nedo_boundary_group'] = group.name
    group.remove(list(range(len(coords))))
    group.add(ids, 1., 'REPLACE')
    obj.nedo.pin_group = group.name


class NEDO_OT_mesh(bpy.types.Operator):
    bl_idname = 'nedo.mesh'
    bl_label = 'Configure Simulation Mesh'
    bl_options = {'REGISTER', 'UNDO'}
    action: bpy.props.StringProperty()
    key: bpy.props.StringProperty()
    cuts: bpy.props.IntProperty(name='Extra subdivision cuts', min=0, max=64, default=0)
    resolution: bpy.props.IntProperty(name='Points on longest axis', min=2, max=48, default=12)

    @classmethod
    def description(cls, context, props):
        return {
            'assign':'Assign this physics module to all selected meshes. Materials and topology stay intact',
            'copy':'Create a local mesh from the evaluated modifier result. Hide the original and keep it editable',
            'fill':'Create an MLS-MPM particle lattice inside the selected closed surface and hide the original',
            'restore':'Show the original again and disable the simulation copy',
            'disable':'Remove the active solver assignment',
            'fixed':'Use selected meshes as stationary collision surfaces',
            'preset':'Load adjustable starting values for the active simulation mesh',
            'pin':'Pin an extreme edge or band along a local axis. Free releases the group without deleting weights',
            'focus':'Select this body in the viewport',
        }.get(props.action,'Set up the selected geometry')

    def invoke(self, context, event):
        if self.action in {'copy','fill'}:
            return context.window_manager.invoke_props_dialog(self)
        return self.execute(context)

    def draw(self, context):
        self.layout.prop(self,'resolution' if self.action=='fill' else 'cuts')
        self.layout.label(text='The original stays in the Outliner.')

    def execute(self, context):
        from .ui import source
        scene, run = context.scene, operators.job
        if (run and self.action not in {'preset','focus'}) or '_nedo_bake' in scene:
            return {'CANCELLED'}
        obj = source(context)
        kind = scene.nedo.module
        try:
            if self.action == 'focus':
                target = scene.objects[self.key]
                if run:
                    target = next(out for (src,_,_), out in zip(run.sources,run.outputs) if src==target)
                for o in context.selected_objects:
                    o.select_set(False)
                target.select_set(True)
                context.view_layer.objects.active=target
            elif self.action == 'preset':
                for prop, value in PRESETS[obj.nedo.kind][self.key].items():
                    setattr(obj.nedo, prop, value)
            elif self.action in {'assign','fixed'}:
                selected = [o for o in context.selected_objects if o.type=='MESH']
                if not selected or any(o.mode!='OBJECT' or o.library or not o.data.vertices for o in selected):
                    raise ValueError("Select local nonempty meshes in Object Mode")
                for mesh in selected:
                    assign(mesh, 'RIGID_BODY' if self.action=='fixed' else kind)
                    mesh.nedo.fixed = self.action=='fixed'
                label = 'Collider' if self.action=='fixed' else LABELS[kind]
                self.report({'INFO'}, f"{label} assigned to {len(selected)} mesh" + ('es' if len(selected)>1 else ''))
            elif self.action == 'copy':
                obj = evaluated_copy(context, context.object, self.cuts)
                assign(obj, kind)
            elif self.action == 'fill':
                obj = evaluated_copy(context, context.object, 0, self.resolution)
                assign(obj, 'MPM')
                self.report({'INFO'}, f"Filled with {len(obj.data.vertices):,} particles")
            elif self.action == 'restore':
                p = obj.nedo
                original = p.original
                if not original:
                    raise ValueError("The original object is missing")
                original.hide_render = p.original_render
                original.hide_set(p.original_hidden)
                original.nedo.kind = p.original_kind
                retarget(context.scene, obj, original)
                p.kind = 'OFF'
                obj.hide_set(True)
                obj.hide_render = True
                original.select_set(True)
                context.view_layer.objects.active = original
            elif self.action == 'disable':
                obj.nedo.kind = 'OFF'
            elif self.action == 'pin':
                pin_boundary(obj,self.key)
            else:
                raise ValueError('Unknown mesh action')
        except (ValueError, KeyError, RuntimeError, StopIteration, AttributeError) as exc:
            self.report({'ERROR'}, str(exc) or 'Select an assigned mesh')
            return {'CANCELLED'}
        return {'FINISHED'}


def command(layout, action, text, key='', icon='NONE'):
    op = layout.operator('nedo.mesh', text=text, icon=icon)
    op.action, op.key = action, key


def picker(layout, context):
    w = context.scene.nedo
    strip = layout.grid_flow(columns=5, even_columns=True, even_rows=True, align=True)
    strip.scale_y = 1.2
    for key, _, _, icon, _ in MODULES:
        strip.prop_enum(w, 'module', key, text='', icon=icon)
    layout.prop(w, 'module', text='')
    obj = context.object
    if context.mode != 'OBJECT':
        return
    meshes = [o for o in context.selected_objects if o.type=='MESH']
    if meshes:
        button = layout.row()
        button.scale_y = 1.15
        suffix = f' to {len(meshes)} meshes' if len(meshes) > 1 else ''
        command(button, 'assign', f'Assign {LABELS[w.module]}{suffix}', icon='ADD')
    else:
        layout.label(text='Select a mesh to assign physics', icon='INFO')
    if obj and obj.type in {'MESH','CURVE','FONT','SURFACE','META'}:
        row = layout.row(align=True)
        command(row, 'copy', 'Simulation Copy', icon='DUPLICATE')
        if meshes:
            command(row, 'fixed', 'Set Collider', icon='LOCKED')
        if w.module=='MPM':
            command(layout,'fill','Fill Volume with Particles',icon='MOD_PARTICLES')
        if obj.nedo.original:
            command(layout, 'restore', 'Return to Original', icon='LOOP_BACK')


def body_list(layout, context, run=None):
    header, body = layout.panel('nedo_body_list', default_closed=True)
    header.label(text='Scene bodies', icon='OUTLINER_OB_MESH')
    if body:
        objects = [src for src,_,_ in run.sources] if run else context.scene.objects
        for obj in objects:
            if obj.nedo.kind not in KINDS:
                continue
            row = body.row(align=True)
            command(row, 'focus', obj.name, obj.name, ICONS[obj.nedo.kind])
            row.label(text='Fixed' if obj.nedo.fixed else LABELS[obj.nedo.kind])


def material(layout, obj, live):
    p = obj.nedo
    row = layout.row(align=True)
    for key in PRESETS[p.kind]:
        command(row, 'preset', key, key)
    if not live and not p.fixed and p.kind in {'CLOTH','SOFT_BODY','FRACTURE'} and obj.mode=='OBJECT':
        layout.label(text='Pin by local axis')
        row = layout.row(align=True)
        for key in ('-X','+X','-Y','+Y','-Z','+Z','Free'):
            command(row,'pin',key,key.upper())
