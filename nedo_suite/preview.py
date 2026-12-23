"""Viewport-only particle and stress overlay, built lazily on the draw thread."""
import bpy
import numpy as np
from . import operators, bridge

handle = None
batches = {}


def draw():
    import gpu
    from gpu_extras.batch import batch_for_shader
    job = operators.job
    if not job or job.scene != bpy.context.scene:
        return
    depth = gpu.state.depth_test_get()
    try:
        gpu.state.depth_test_set('LESS_EQUAL')
        for (src, _, _), obj in zip(job.sources, job.outputs):
            particles = src.nedo.kind == 'MPM' or (src.nedo.debris and not len(obj.data.edges))
            if not (particles or job.scene.nedo.overlay) or not obj.visible_get():
                continue
            key = obj.as_pointer()
            if key not in batches:
                m = obj.data
                x = bridge.read(m.vertices,'co',3)
                stress = bridge.read(m.attributes['nedo_stress'].data,'value',1).ravel()
                t = np.clip(stress/max(.001, src.nedo.elastic*.15),0,1)
                rgba = np.column_stack((.08+.92*t,.75-.55*t,1.-.95*t,np.ones_like(t)))
                shader = gpu.shader.from_builtin('SMOOTH_COLOR')
                batch = batch_for_shader(shader,'POINTS',{'pos':x,'color':rgba})
                batches[key] = shader,batch
            shader,batch = batches[key]
            gpu.state.point_size_set(6 if particles else 4)
            shader.bind()
            batch.draw(shader)
        if job.grab:
            from .grab import draw_handle
            draw_handle(job)
    except ReferenceError:
        batches.clear()
    finally:
        gpu.state.point_size_set(1)
        gpu.state.depth_test_set(depth)


def install():
    global handle
    if not bpy.app.background:
        handle = bpy.types.SpaceView3D.draw_handler_add(draw,(), 'WINDOW','POST_VIEW')


def remove():
    global handle
    if handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(handle,'WINDOW')
        handle = None
    batches.clear()


class NEDO_OT_demo(bpy.types.Operator):
    bl_idname = 'nedo.hammock'
    bl_label = 'Add Cloth Catch Demo'
    bl_description = 'Add a pinned cloth net and a falling rigid ball at the 3D cursor'
    bl_options = {'REGISTER','UNDO'}

    def execute(self, context):
        import bmesh
        scene = context.scene
        n = 13
        cloth = bpy.data.meshes.new('Catch net')
        points = [(2*i/(n-1)-1,2*j/(n-1)-1,1.) for j in range(n) for i in range(n)]
        faces = [(a,a+1,a+1+n,a+n) for a in range(n*(n-1)) if a%n!=n-1]
        cloth.from_pydata(points,[],faces)
        cloth.update()
        sphere = bpy.data.meshes.new('Ball')
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm,subdivisions=2,radius=.29)
        bm.to_mesh(sphere)
        bm.free()
        for mesh,kind,z,mass in [(sphere,'RIGID_BODY',1.75,.012),(cloth,'CLOTH',0.,.01)]:
            obj = bpy.data.objects.new(mesh.name,mesh)
            scene.collection.objects.link(obj)
            obj.location = scene.cursor.location
            obj.location.z += z
            obj.nedo.kind = kind
            obj.nedo.mass = mass
            obj.select_set(True)
        obj.vertex_groups.new(name='pin').add([i for i in range(n*n) if i%n in (0,n-1)],1.,'REPLACE')
        context.view_layer.objects.active = obj
        self.report({'INFO'},'Net and ball added. Start Live Viewport Sim')
        return {'FINISHED'}


class NEDO_OT_pendulum(bpy.types.Operator):
    bl_idname = 'nedo.pendulum'
    bl_label = 'Add Hinged Pendulum Demo'
    bl_description = 'Swing a rigid arm carrying a stitched soft ball over a pinned cloth'
    bl_options = {'REGISTER','UNDO'}

    def execute(self, context):
        import bmesh
        from mathutils import Vector
        scene = context.scene

        def part(name,kind,location,color,build):
            mesh = bpy.data.meshes.new(name)
            bm = bmesh.new()
            build(bm)
            bm.to_mesh(mesh)
            bm.free()
            mesh.update()
            o = bpy.data.objects.new(name,mesh)
            scene.collection.objects.link(o)
            o.location = scene.cursor.location + Vector(location)
            mat = bpy.data.materials.new(name)
            mat.diffuse_color = (*color,1.)
            mesh.materials.append(mat)
            o.nedo.kind = kind
            o.nedo.mass = .01
            o.nedo.radius = .02
            return o

        def box(size):
            def make(bm):
                bmesh.ops.create_cube(bm,size=1)
                bmesh.ops.scale(bm,vec=size,verts=list(bm.verts))
            return make

        base = part('Axle','RIGID_BODY',(0,0,2.1),(.12,.16,.2),box((.16,.45,.16)))
        base.nedo.fixed = True
        arm = part('Swing arm','RIGID_BODY',(.6,.04,2.06),(.96,.46,.04),box((1.2,.08,.08)))
        arm.nedo.anchor = min(range(8),key=lambda i:(arm.data.vertices[i].co-Vector((-.6,-.04,.04))).length)
        arm.nedo.joint = base
        arm.nedo.constraint = 'HINGE'
        arm.nedo.axis = (0,1,0)
        arm.nedo.collide = False
        # Use the free end as the source of a stitch to the ball.
        # The arm already owns the hinge, so a small welded connector provides the other anchor.
        tip = part('End fitting','RIGID_BODY',(1.2,0,2.02),(.12,.16,.2),box((.08,.08,.08)))
        tip.nedo.joint = arm
        tip.nedo.constraint = 'WELD'
        tip.nedo.collide = False
        tip.nedo.anchor = min(range(8),key=lambda i:tip.data.vertices[i].co.z)
        top = tip.location + tip.data.vertices[tip.nedo.anchor].co - scene.cursor.location
        ball = part('Soft bob','SOFT_BODY',top-Vector((0,0,.27)),(.95,.1,.04),
                    lambda bm:bmesh.ops.create_icosphere(bm,subdivisions=2,radius=.27))
        ball.nedo.anchor = max(range(len(ball.data.vertices)),key=lambda i:ball.data.vertices[i].co.z)
        ball.nedo.joint = tip
        ball.nedo.collide = False
        ball.nedo.mass = .004
        ball.nedo.elastic = 550
        for face in ball.data.polygons:
            face.use_smooth = True
        net = part('Trampoline','CLOTH',(0,0,.53),(.04,.24,.62),
                   lambda bm:bmesh.ops.create_grid(bm,x_segments=10,y_segments=10,size=1.1))
        net.vertex_groups.new(name='pin').add([v.index for v in net.data.vertices if abs(v.co.y)>1.09],1.,'REPLACE')
        net.nedo.elastic = 700
        net.nedo.bend = 10
        context.view_layer.objects.active = arm
        arm.select_set(True)
        return {'FINISHED'}


class NEDO_OT_swatch(bpy.types.Operator):
    bl_idname = 'nedo.swatch'
    bl_label = 'Add Pinned Cloth'
    bl_description = 'Add a subdivided fabric sample with a pinned back edge'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if operators.job or context.mode != 'OBJECT':
            return {'CANCELLED'}
        n = 11
        points = [((i/(n-1)-.5)*2.4, (j/(n-1)-.5)*2, .5) for j in range(n) for i in range(n)]
        faces = [(i, i+1, i+n+1, i+n) for i in range(n*(n-1)) if i%n != n-1]
        mesh = bpy.data.meshes.new('Fabric')
        mesh.from_pydata(points, [], faces)
        mesh.update()
        for face in mesh.polygons:
            face.use_smooth = True
        obj = bpy.data.objects.new('Pinned fabric', mesh)
        context.collection.objects.link(obj)
        obj.location = context.scene.cursor.location
        obj.nedo.kind = 'CLOTH'
        obj.nedo.elastic = 500
        obj.nedo.mass = .022
        obj.nedo.bend = 2
        obj.nedo.damping = .85
        obj.vertex_groups.new(name='pin').add(list(range(n*(n-1),n*n)), 1., 'REPLACE')
        mat = bpy.data.materials.new('Indigo weave')
        mat.diffuse_color = (.05,.23,.62,1)
        mesh.materials.append(mat)
        for other in context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return {'FINISHED'}
