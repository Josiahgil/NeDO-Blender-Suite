"""Object-bound physics graphs. Connections choose the bodies in a run."""
import bpy
from . import operators
from .properties import KINDS

TREE = 'NEDOPhysicsTree'


class NEDOPhysicsTree(bpy.types.NodeTree):
    bl_idname = TREE
    bl_label = 'NEDO Physics'
    bl_icon = 'PHYSICS'


class PhysicsNode:
    @classmethod
    def poll(cls, tree):
        return tree.bl_idname == TREE


def is_mesh(self, obj):
    return obj.type == 'MESH'


class NEDOMeshNode(PhysicsNode, bpy.types.Node):
    bl_idname = 'NEDOMeshNode'
    bl_label = 'Mesh Source'
    bl_icon = 'MESH_DATA'
    target: bpy.props.PointerProperty(type=bpy.types.Object, poll=is_mesh, name='Mesh')

    def init(self, context):
        self.width = 195
        self.outputs.new('NodeSocketGeometry', 'Mesh')

    def draw_buttons(self, context, layout):
        row = layout.row()
        row.enabled = operators.job is None
        row.prop(self, 'target', text='')
        if self.target:
            layout.label(text=f"{len(self.target.data.vertices):,} vertices")


def connected(socket):
    links = [link for link in socket.links if link.is_valid and not link.is_muted]
    return links[0].from_node if len(links) == 1 else None


class NEDOSolverNode(PhysicsNode, bpy.types.Node):
    bl_idname = 'NEDOSolverNode'
    bl_label = 'Physics Module'
    bl_icon = 'PHYSICS'

    def init(self, context):
        self.width = 225
        self.inputs.new('NodeSocketGeometry', 'Mesh')
        self.outputs.new('NodeSocketGeometry', 'Body')

    def draw_buttons(self, context, layout):
        src = connected(self.inputs[0])
        if not isinstance(src, NEDOMeshNode) or not src.target:
            layout.label(text='Connect a mesh source')
            return
        p = src.target.nedo
        setup = layout.column()
        setup.enabled = operators.job is None
        setup.prop(p, 'kind', text='')
        if p.kind == 'OFF':
            return
        setup.prop(p, 'fixed')
        if p.kind in {'CLOTH','SOFT_BODY','FRACTURE'}:
            setup.prop_search(p, 'pin_group', src.target, 'vertex_groups', text='Pins')
        if p.kind == 'MPM':
            layout.prop(p, 'material')
        if p.kind != 'RIGID_BODY':
            layout.prop(p, 'elastic')
        if p.kind == 'CLOTH':
            layout.prop(p, 'bend')
        if p.kind in {'CLOTH','SOFT_BODY','FRACTURE'}:
            layout.prop(p, 'threshold')
        for key in ('mass', 'damping', 'radius'):
            layout.prop(p, key)


class NEDOWorldNode(PhysicsNode, bpy.types.Node):
    bl_idname = 'NEDOWorldNode'
    bl_label = 'Coupled World'
    bl_icon = 'WORLD'

    def init(self, context):
        self.width = 230
        self.inputs.new('NodeSocketGeometry', 'Body 1')

    def draw_buttons(self, context, layout):
        w = context.scene.nedo
        layout.prop(w, 'gravity', index=2, text='Gravity Z')
        for key in ('substeps', 'passes', 'preview'):
            layout.prop(w, key)
        setup = layout.column()
        setup.enabled = operators.job is None
        setup.prop(w, 'device', expand=True)
        setup.operator('nedo.graph', text='Add body', icon='ADD').action = 'append'
        row = setup.row(align=True)
        row.operator('nedo.graph', text='Start Graph', icon='PLAY').action = 'run'
        row.operator('nedo.graph', text='Bake', icon='RENDER_ANIMATION').action = 'bake'


def output(tree):
    if not tree or tree.bl_idname != TREE:
        raise ValueError('Choose a NEDO physics graph')
    ends = [node for node in tree.nodes if isinstance(node, NEDOWorldNode)]
    if len(ends) != 1:
        raise ValueError('Keep one Coupled World in this graph')
    return ends[0]


def append_body(tree, obj=None):
    end = output(tree)
    socket = next((s for s in end.inputs if not s.is_linked), None)
    if socket is None:
        socket = end.inputs.new('NodeSocketGeometry', f'Body {len(end.inputs)+1}')
    y = -330 * sum(isinstance(n, NEDOSolverNode) for n in tree.nodes)
    mesh = tree.nodes.new('NEDOMeshNode')
    mesh.location = -550, y
    mesh.target = obj
    solver = tree.nodes.new('NEDOSolverNode')
    solver.location = -280, y
    mesh.select = solver.select = False
    tree.links.new(mesh.outputs[0], solver.inputs[0])
    tree.links.new(solver.outputs[0], socket)
    return mesh, solver


def create(scene, objects):
    tree = bpy.data.node_groups.new('NEDO • ' + scene.name, TREE)
    end = tree.nodes.new('NEDOWorldNode')
    end.location = 50, -165 * max(0, len(objects)-1)
    end.select = False
    for obj in objects or [None]:
        append_body(tree, obj)
    scene.nedo.graph = tree
    return tree


def resolve(scene, tree):
    targets = []
    for socket in output(tree).inputs:
        if not socket.is_linked:
            continue
        solver = connected(socket)
        if not isinstance(solver, NEDOSolverNode):
            raise ValueError(f'{socket.name} requires a Physics Module')
        src = connected(solver.inputs[0])
        if not isinstance(src, NEDOMeshNode) or not src.target:
            raise ValueError(f'{socket.name} needs a mesh source')
        obj = src.target
        if obj.name not in scene.objects or obj.nedo.kind not in KINDS:
            raise ValueError(f'Assign a solver to {obj.name} in this scene')
        if obj in targets:
            raise ValueError(f'{obj.name} is connected twice')
        targets.append(obj)
    if not targets:
        raise ValueError('Connect a module to Coupled World')
    return targets


def display(context, tree):
    area = context.area
    if not area or area.type not in {'VIEW_3D', 'NODE_EDITOR'}:
        return
    area.type = 'NODE_EDITOR'
    area.ui_type = TREE
    editor = area.spaces.active
    editor.pin = True
    editor.node_tree = tree
    editor.show_region_ui = False
    area.tag_redraw()
    window = context.window

    # Node dimensions are first calculated while drawing the editor.
    def frame():
        try:
            if area.type != 'NODE_EDITOR' or area.spaces.active.node_tree != tree:
                return
            region = next(r for r in area.regions if r.type == 'WINDOW')
            with bpy.context.temp_override(window=window, area=area, region=region):
                if bpy.ops.node.view_all.poll():
                    bpy.ops.node.view_all()
        except (ReferenceError, RuntimeError, StopIteration, TypeError):
            return  # Screen or tree changed during setup.

    bpy.app.timers.register(frame, first_interval=.15)


class NEDO_OT_graph(bpy.types.Operator):
    bl_idname = 'nedo.graph'
    bl_label = 'NEDO Physics Nodes'
    action: bpy.props.StringProperty(default='open')

    def execute(self, context):
        scene = context.scene
        if self.action == 'return':
            context.area.type = 'VIEW_3D'
            return {'FINISHED'}
        tree = (context.space_data.node_tree if context.area and context.area.type == 'NODE_EDITOR'
                else scene.nedo.graph)
        try:
            if self.action == 'open':
                output(tree)
                display(context, tree)
                return {'FINISHED'}
            if operators.job or '_nedo_bake' in scene:
                raise ValueError('End the current run before configuring another graph')
            if self.action == 'create':
                objects = [o for o in scene.objects if o.type == 'MESH' and o.nedo.kind in KINDS]
                if not objects:
                    objects = [o for o in context.selected_objects if o.type == 'MESH']
                tree = create(scene, objects)
                display(context, tree)
            elif self.action == 'append':
                append_body(tree)
                display(context, tree)
            elif self.action in {'run','bake'}:
                targets = resolve(scene, tree)
                operators.start(scene, self.action == 'run', targets)
                if context.area and context.area.type == 'NODE_EDITOR':
                    context.area.type = 'VIEW_3D'
            else:
                raise ValueError('Unknown graph action')
        except (ValueError, RuntimeError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


def header(self, context):
    if context.space_data.tree_type == TREE:
        row = self.layout.row(align=True)
        row.operator('nedo.graph', text='3D View', icon='VIEW3D').action = 'return'
        if not operators.job:
            row.operator('nedo.graph', text='Add Body', icon='ADD').action = 'append'
            row.operator('nedo.graph', text='Start Graph', icon='PLAY').action = 'run'


def panel(layout, context):
    graph = context.scene.nedo.graph
    row = layout.row(align=True)
    if graph and graph.bl_idname == TREE:
        row.operator('nedo.graph', text='Physics Nodes', icon='NODETREE').action = 'open'
        row.operator('nedo.graph', text='Start Graph', icon='PLAY').action = 'run'
        row.operator('nedo.graph', text='', icon='ADD').action = 'create'
    else:
        row.operator('nedo.graph', text='Create Physics Graph', icon='NODETREE').action = 'create'


CLASSES = (NEDOPhysicsTree, NEDOMeshNode, NEDOSolverNode, NEDOWorldNode, NEDO_OT_graph)
