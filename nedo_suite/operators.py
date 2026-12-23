"""Blender operator boundary. Solver state stays in the worker."""
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import bpy
from bpy.app.handlers import persistent
import numpy as np
from . import bridge, session
from .coupling import graph

job = None
status = ''


def clear(preserve=False):
    global job, status
    if not job:
        return
    current, job = job, None
    current.stop()
    current.restore()
    if preserve and current.ready and not current.error:
        try:
            current.scene.nedo.saved_cache = str(current.root)
        except ReferenceError:
            pass
    if current.owned and (not preserve or current.live or not current.ready):
        shutil.rmtree(current.root, ignore_errors=True)
    try:
        current.scene.pop('_nedo_bake', None)
    except ReferenceError:
        pass
    status = ''


@persistent
def reset(*args):
    from . import live
    global status
    live.pending = None
    clear(preserve=True)
    status = ''


@persistent
def playback(scene, *args):
    if job and job.scene == scene and job.ready and not job.error:
        try:
            job.play_frame()
        except Exception as exc:
            job.error = str(exc)


def redraw():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type in {'VIEW_3D', 'NODE_EDITOR'}:
                area.tag_redraw()


def stop_timeline():
    screen = bpy.context.screen
    if screen and screen.is_animation_playing and bpy.ops.screen.animation_cancel.poll():
        bpy.ops.screen.animation_cancel(restore_frame=False)


def poll():
    global status
    if not job or job.ready or job.error:
        return None
    try:
        if job.scene != bpy.context.scene:
            if job.live:
                clear()
                return None
            return .25
        if any(out.mode != 'OBJECT' for out in job.outputs):
            if job.live:
                job.pause(True)
            return .2
        timeline = job.timeline
        changed = job.tick()
        if changed or job.ready:
            status = f'{job.state} • {job.device} • Frame {job.last}'
            if timeline and job.ready:
                stop_timeline()
            redraw()
    except Exception as exc:
        job.stop()
        job.error = status = str(exc) or type(exc).__name__
        job.grab = None
        print('NEDO Suite', status, job.root)
        if job.timeline:
            stop_timeline()
        redraw()
        return None
    if job.ready:
        return None
    return .05 if job.paused and not job.stepping else (.005 if job.live else .08)


def start(scene, live, targets=None):
    global job, status
    if job or '_nedo_bake' in scene:
        raise ValueError("Close the active session first")
    job = session.launch(scene, live, targets)
    status = 'Starting worker'
    if not bpy.app.timers.is_registered(poll):
        bpy.app.timers.register(poll)


def reconnect(scene,discard=False):
    global job,status
    if job:
        raise ValueError("Clear the active job first")
    path,records = json.loads(scene['_nedo_bake'])
    root = Path(path)
    if not discard and not (root/'done').is_file():
        raise ValueError("Bake directory missing")
    sources = [(scene.objects[name],h,r) for name,h,r,_ in records]
    outputs = [scene.objects[out] for _,_,_,out in records]
    if not all(o.name.startswith('NEDO • ') and o.type=='MESH'
               and 'nedo_velocity' in o.data.attributes for o in outputs):
        raise ValueError("Preview objects have changed")
    cfg = {} if discard else json.loads((root/'scene.json').read_text())
    job = session.Session(scene, root, sources, outputs, cfg, owned=False, ready=True)
    if discard:
        clear()
        return
    status = 'Reconnected • Cache read only'
    playback(scene)


def load_cache(scene):
    """Attach a take without granting delete permissions on the chosen directory."""
    global job, status
    if job or '_nedo_bake' in scene:
        raise ValueError("Close the current playback first")
    root = Path(bpy.path.abspath(scene.nedo.saved_cache)).resolve()
    if not (root/'done').is_file():
        raise ValueError("Choose a completed NEDO run directory")
    cfg = json.loads((root/'scene.json').read_text())
    sources = []
    with np.load(root / f"{int(cfg['start'])}.npz", allow_pickle=False) as data:
        for i, params in enumerate(cfg['objects']):
            obj = scene.objects.get(params['name'])
            if (not obj or obj.type != 'MESH' or obj.mode != 'OBJECT'
                    or len(obj.data.vertices) != len(data[f'{i}/x'])
                    or obj.nedo.kind != params['kind']):
                raise ValueError(f"Source mismatch for {params['name']}")
            sources.append((obj, obj.hide_get(), obj.hide_render))
    current = session.Session(scene, root, sources, [], cfg, owned=False)
    scene.frame_set(cfg['start'])
    try:
        bridge.apply_frame(current, root / f"{cfg['start']}.npz")
        current.finish()
    except Exception:
        current.restore()
        scene.pop('_nedo_bake', None)
        raise
    job = current
    status = 'Reconnected • Cache read only'


def convert(scene):
    if not job or job.scene!=scene or not job.ready:
        raise ValueError("Bake before converting")
    count = 0
    for obj in job.outputs:
        mesh = obj.data
        labels = bridge.read(mesh.attributes['nedo_island'].data,'value',1,'i').ravel()
        if not any(a.value for a in mesh.attributes['nedo_fracture'].data):
            continue
        x = bridge.read(mesh.vertices,'co',3)
        v = bridge.read(mesh.attributes['nedo_velocity'].data,'vector',3)
        edges = bridge.read(mesh.edges,'vertices',2,'i')
        faces = bridge.read(mesh.loop_triangles,'vertices',3,'i')
        for label in np.unique(labels):
            ids = np.flatnonzero(labels==label)
            index = np.full(len(x),-1)
            index[ids] = np.arange(len(ids))
            def subset(arr):
                return index[arr[(labels[arr]==label).all(1)]]
            center = x[ids].mean(0)
            m = bridge.geometry('Shard',x[ids]-center,subset(edges),subset(faces))
            m.attributes.new('nedo_velocity','FLOAT_VECTOR','POINT').data.foreach_set('vector',v[ids].ravel())
            shard = bpy.data.objects.new('Shard',m)
            scene.collection.objects.link(shard)
            shard.location = center
            count += 1
    if not count:
        raise ValueError("No broken geometry at this frame")


class Action(bpy.types.Operator):
    bl_idname = 'nedo.action'
    bl_label = 'NEDO Suite'
    mode: bpy.props.StringProperty()

    @classmethod
    def description(cls, context, properties):
        return {
            'range': 'Set Blender playback range to exactly these cached frames',
            'load': 'Open the selected NEDO run folder with the matching source objects',
            'live': 'Start the external solver from the source meshes',
            'pause': 'Pause or resume without losing simulation state',
            'step': 'Advance one solver frame using current parameters',
            'clear': 'End this preview and restore the original meshes',
            'record': 'Capture the current pose and subsequent live interactions to a frame cache',
            'commit': 'Finish the take and switch to timeline playback',
            'bake': 'Solve the scene frame range from the source meshes at bake quality',
            'embed': 'Create independent meshes with animated shape keys',
            'validate': 'Check assignments, topology and coupling settings',
            'convert': 'Create mesh objects for broken islands on the current frame',
            'delete': 'Remove generated playback meshes and the current run directory',
            'detach': 'Restore the source meshes and keep the cache files on disk',
        }.get(properties.mode, 'Manage NEDO simulation')

    def invoke(self, context, event):
        if self.mode == 'delete':
            return context.window_manager.invoke_confirm(self, event, title="Delete this bake?", confirm_text="Delete bake")
        return self.execute(context)

    def execute(self, context):
        global status
        scene = context.scene
        mode = self.mode
        try:
            if job and job.scene != scene:
                raise ValueError("Return to the simulation scene")
            if mode in ('reconnect', 'discard'):
                reconnect(scene, mode == 'discard')
            elif mode == 'load':
                load_cache(scene)
            elif mode == 'validate':
                cfg, _, _ = bridge.snapshot(scene, False)
                pairs = list(graph([SimpleNamespace(**o) for o in cfg['objects']]))
                status = ''
                self.report({'INFO'}, f"{len(cfg['objects'])} bodies • {len(pairs)} active two-way pairs")
            elif mode == 'release':
                job.dragging = False
                job.grab = None
            elif mode == 'range':
                scene.frame_start = job.config['start']
                scene.frame_end = job.config['end']
                scene.frame_set(scene.frame_start)
            elif mode == 'rewind':
                scene.frame_set(job.config['start'])
            elif mode == 'pause':
                if not job.paused and job.timeline:
                    stop_timeline()
                    job.pause(True)
                else:
                    job.pause(not job.paused)
            elif mode == 'step':
                if not job:
                    start(scene, True)
                if job.timeline:
                    stop_timeline()
                job.pause(True)
                job.stepping = True
            elif mode == 'record':
                job.record()
            elif mode == 'commit':
                if job.timeline:
                    stop_timeline()
                job.commit()
                status = 'Recorded'
            elif mode in ('clear', 'delete', 'detach') or mode == 'live' and job and job.live:
                if job and job.timeline:
                    stop_timeline()
                clear(preserve=mode == 'detach')
            elif mode == 'embed':
                embed(scene)
            elif mode == 'convert':
                convert(scene)
            elif mode == 'dismiss':
                status = ''
            elif mode in ('live', 'bake'):
                if mode == 'bake' and job and job.live and not job.take:
                    if job.timeline:
                        stop_timeline()
                    targets = [src for src,_,_ in job.sources]
                    clear()
                    start(scene, False, targets)
                else:
                    start(scene, mode == 'live')
            else:
                raise ValueError('Unknown simulation command')
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        redraw()
        return {'FINISHED'}


class NEDO_OT_selection(bpy.types.Operator):
    bl_idname = 'nedo.selection'
    bl_label = 'Use selected vertices'
    bl_options = {'REGISTER','UNDO'}
    anchor: bpy.props.BoolProperty()

    def execute(self,context):
        import bmesh
        obj = context.edit_object
        if not obj or obj.type!='MESH' or job:
            return {'CANCELLED'}
        mesh = bmesh.from_edit_mesh(obj.data)
        mesh.verts.index_update()
        selected = [v for v in mesh.verts if v.select]
        if self.anchor:
            if len(selected)!=1:
                self.report({'ERROR'},'Select one vertex for the joint')
                return {'CANCELLED'}
            obj.nedo.anchor = selected[0].index
        elif selected:
            name = obj.nedo.pin_group or 'pin'
            obj.nedo.pin_group = name
            group = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
            layer = mesh.verts.layers.deform.verify()
            for v in mesh.verts:
                if v.select:
                    v[layer][group.index] = 1.
            bmesh.update_edit_mesh(obj.data)
        return {'FINISHED'}


def embed(scene):
    """Make the current constant-topology bake independent of external cache files."""
    global job,status
    if not job or job.scene!=scene or job.live or not job.ready or not (job.root/'done').exists():
        raise ValueError("Finish baking first")
    cfg = json.loads((job.root/'scene.json').read_text())
    frames = range(cfg['start'],cfg['end']+1)
    if len(frames)<2:
        raise ValueError('Bake at least two frames')
    for f in frames:
        with np.load(job.root/f'{f}.npz') as data:
            for i,out in enumerate(job.outputs):
                if (len(data[f'{i}/edges'])!=len(out.data.edges) or
                    len(data[f'{i}/faces'])!=len(out.data.loop_triangles) or
                    len(data[f'{i}/x'])!=len(out.data.vertices)):
                    raise ValueError('Shape keys require constant topology')
    made = []
    try:
        for out in job.outputs:
            obj = bpy.data.objects.new('Baked • '+out.name.removeprefix('NEDO • '),out.data.copy())
            made.append(obj)
            scene.collection.objects.link(obj)
            for name in ('nedo_velocity','nedo_stress','nedo_island','nedo_fracture'):
                attr = obj.data.attributes.get(name)
                if attr:
                    obj.data.attributes.remove(attr)
        for f in frames:
            with np.load(job.root/f'{f}.npz') as data:
                for i,obj in enumerate(made):
                    key = obj.shape_key_add(name=f'Frame {f}',from_mix=False)
                    key.data.foreach_set('co',data[f'{i}/x'].astype('f').ravel())
                    key.interpolation = 'KEY_LINEAR'
                    keys = obj.data.shape_keys
                    keys.use_relative = False
                    keys.eval_time = key.frame
                    keys.keyframe_insert(data_path='eval_time',frame=f)
    except Exception:
        for obj in made:
            mesh = obj.data
            bpy.data.objects.remove(obj,do_unlink=True)
            bpy.data.meshes.remove(mesh)
        raise
    # Keep the source objects hidden as in playback, retain the original cache.
    job.sources = []
    clear(preserve=True)
    scene.frame_set(scene.frame_current)
    status = 'Embedded • Unhide sources to edit'
