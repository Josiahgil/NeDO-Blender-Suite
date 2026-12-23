"""Session controls and active-object properties for the 3D View sidebar."""
import textwrap
import bpy
from . import operators, runtime, workshop, nodes
from .properties import KINDS


def button(layout, mode, label, icon='NONE'):
    layout.operator('nedo.action', text=label, icon=icon).mode = mode


def section(layout, key, label, closed=True):
    header, body = layout.panel('nedo_' + key, default_closed=closed)
    header.label(text=label)
    return body


def message(layout, context, text):
    width = max(20, int(context.region.width / (7 * context.preferences.system.ui_scale))-5)
    for line in textwrap.wrap(text, width):
        layout.label(text=line)


def device_status(layout, context, run):
    if run.device == 'CUDA':
        model = run.hardware.removeprefix('NVIDIA GeForce ')
        layout.label(text=f"CUDA  ·  {model}", icon='CHECKMARK')
    elif run.device:
        layout.label(text=run.device, icon='INFO')
        if run.reason:
            message(layout, context, 'Fallback • ' + run.reason)
    elif not run.ready:
        layout.label(text='Initializing ' + run.config.get('runtime','worker'), icon='TIME')


def draw_live(layout, context, run):
    w = context.scene.nedo
    top = layout.row()
    top.label(text='REC' if run.state=='Recording' else run.state, icon='REC' if run.take else 'PHYSICS')
    if run.last is not None:
        top.label(text=f"Frame {run.last}")
        if not run.paused and run.fps:
            top.label(text=f"{run.fps:.1f} fps")
    row = layout.row(align=True)
    row.scale_y = 1.35
    button(row, 'pause', 'Resume' if run.paused else 'Pause', 'PLAY' if run.paused else 'PAUSE')
    button(row, 'step', 'Step', 'FRAME_NEXT')
    if not run.take:
        button(row, 'clear', 'Reset', 'LOOP_BACK')
    row = layout.row(align=True)
    row.enabled = bool(run.outputs)
    row.scale_y = 1.2
    if run.dragging:
        button(row, 'release', 'Exit Grab', 'CANCEL')
    else:
        row.operator('nedo.grab', text='Grab & Drag', icon='HAND')
    if run.take:
        button(row, 'commit', f'Finish ({run.count})', 'CHECKMARK')
    else:
        button(row, 'record', 'Record Take', 'REC')
    if run.dragging:
        message(layout, context, 'Drag the surface in the viewport. Esc exits.')
    if run.take:
        layout.progress(factor=min(1., run.count / (run.config['end'] - run.config['start'] + 1)),
                        type='BAR', text=f"Recording from frame {run.config['start']}")
    device_status(layout, context, run)
    layout.prop(w, 'gravity', text='Gravity Z', index=2)
    layout.prop(w, 'overlay', text='Strain overlay')
    brush = section(layout, 'brush', 'Interaction')
    if brush:
        for key in ('grab_radius', 'grab_strength', 'pull'):
            brush.prop(w, key)
        brush.label(text='Shift + RMB moves the cursor')
    quality = section(layout, 'quality', 'Solver')
    if quality:
        for key in ('gravity', 'substeps', 'preview', 'passes', 'limit'):
            quality.prop(w, key)
        quality.label(text=run.config['runtime'])
        if run.device == 'CUDA':
            quality.label(text=f"GPU solver passes   {run.kernels}")
        quality.label(text=f"Neural steps accepted   {run.accepted} / {run.calls}")
    if len(run.sources) > 1:
        workshop.body_list(layout, context, run)
    if not run.take:
        cache = section(layout, 'live_cache', 'Bake from source')
        if cache:
            message(cache, context, 'Restarts from the original mesh. Use Record Take to keep gestures.')
            cache.prop(w, 'iterations')
            cache.prop(w, 'cache')
            if not w.cache:
                cache.label(text='Beside the .blend' if bpy.data.filepath else 'Temporary until you choose a folder', icon='INFO')
            button(cache, 'bake', 'Restart & Bake', 'RENDER_ANIMATION')


class NEDO_PT_world(bpy.types.Panel):
    bl_label = 'NEDO Suite World'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'NEDO'

    def draw(self, context):
        layout, scene, run = self.layout, context.scene, operators.job
        w = scene.nedo
        if run and run.scene != scene:
            layout.label(text=f"Session in {run.scene.name}")
            return
        if run and run.error:
            layout.label(text='Simulation stopped', icon='ERROR')
            message(layout, context, run.error)
            if run.take and run.count:
                button(layout, 'commit', 'Keep Recorded Frames')
            button(layout, 'clear', 'Restore Sources', 'LOOP_BACK')
            return
        if run and any(o.mode != 'OBJECT' for o in run.outputs):
            message(layout, context, 'Press Tab to return to Object Mode. Edit the source after reset.')
            return
        if run and run.live:
            draw_live(layout, context, run)
            return
        if run:
            cfg = run.config
            start, end = cfg['start'], cfg['end']
            device_status(layout, context, run)
            if not run.ready:
                layout.label(text=f"Baking   {run.last or start} / {end}", icon='TIME')
                layout.progress(factor=max(0., ((run.last or start)-start)/max(1, end-start)), type='BAR')
                button(layout, 'clear', 'Cancel Bake', 'CANCEL')
                return
            kind = 'Recorded take' if cfg.get('recorded') else 'Baked'
            layout.label(text=f"{kind}   ·   {start} – {end}", icon='CHECKMARK')
            if not start <= scene.frame_current <= end:
                layout.label(text='Outside cached range', icon='INFO')
            row = layout.row(align=True)
            button(row, 'rewind', 'First Frame', 'REW')
            button(row, 'range', 'Fit Timeline')
            button(layout, 'embed', 'Embed as Shape Keys', 'SHAPEKEY_DATA')
            button(layout, 'convert', 'Convert Fractured Shards')
            layout.prop(w, 'overlay')
            button(layout, 'detach', 'Close Playback & Keep Files')
            layout.label(text=run.root.name, icon='FILE_FOLDER')
            if run.owned:
                button(layout, 'delete', 'Delete Bake', 'TRASH')
            return
        if '_nedo_bake' in scene:
            layout.label(text='Saved simulation', icon='FILE_TICK')
            button(layout, 'reconnect', 'Reconnect Saved Bake', 'LINKED')
            button(layout, 'discard', 'Restore Sources')
            return
        if operators.status:
            message(layout, context, operators.status)
            button(layout, 'dismiss', 'Dismiss')
        count = sum(o.type == 'MESH' and o.nedo.kind != 'OFF' for o in scene.objects)
        if context.mode == 'OBJECT':
            workshop.picker(layout, context)
        layout.separator()
        layout.prop(w, 'device', expand=True)
        if count:
            layout.label(text=f"{count} assigned   ·   Ready", icon='CHECKMARK')
        row = layout.row(align=True)
        row.enabled = count > 0 and context.mode == 'OBJECT'
        row.scale_y = 1.4
        button(row, 'live', 'Start Live', 'PLAY')
        button(row, 'step', 'Step', 'FRAME_NEXT')
        layout.prop(w, 'autoplay')
        if context.mode == 'OBJECT':
            nodes.panel(layout, context)
            if count:
                workshop.body_list(layout, context)
        solver = section(layout, 'setup', 'Solver settings')
        if solver:
            for key in ('gravity','substeps','preview','passes','limit','overlay'):
                solver.prop(w, key)
            solver.label(text=runtime.interpreter('AUTO' if w.device!='CPU' else 'CPU')[1])
            button(solver, 'validate', 'Validate Coupling Graph', 'CHECKMARK')
        cache = section(layout, 'cache', 'Bake & cache')
        if cache:
            cache.prop(w, 'cache')
            if not w.cache:
                cache.label(text='Beside the .blend' if bpy.data.filepath else 'Temporary until you choose a folder', icon='INFO')
            cache.prop(w, 'iterations')
            button(cache, 'bake', f'Bake Range  {scene.frame_start} – {scene.frame_end}', 'RENDER_ANIMATION')
            cache.separator()
            cache.prop(w, 'saved_cache')
            if w.saved_cache:
                button(cache, 'load', 'Load Existing Take', 'FILE_FOLDER')
        if context.mode == 'OBJECT':
            demos = section(layout, 'examples', 'Add examples')
            if demos:
                demos.operator('nedo.swatch', icon='MOD_CLOTH')
                demos.operator('nedo.hammock', icon='MESH_ICOSPHERE')
                demos.operator('nedo.pendulum', icon='CONSTRAINT')


def source(context):
    run = operators.job
    active = context.object
    if not run:
        return active if active and active.type == 'MESH' else None
    if run.error or run.scene != context.scene or not run.live:
        return None
    for i, (src, _, _) in enumerate(run.sources):
        if src == active or (i < len(run.outputs) and run.outputs[i] == active):
            return src
    return run.sources[0][0] if run.sources else None


class NEDO_PT_object(bpy.types.Panel):
    bl_label = 'Solver Assignment'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'NEDO'

    @classmethod
    def poll(cls, context):
        return source(context) is not None and '_nedo_bake' not in context.scene

    def draw(self, context):
        layout = self.layout
        obj = source(context)
        p = obj.nedo
        live = operators.job is not None
        if live:
            layout.label(text=f"{obj.name}  ·  {p.kind.replace('_',' ').title()}", icon='MESH_DATA')
        else:
            layout.label(text=obj.name, icon='MESH_DATA')
            layout.prop(p, 'kind')
        if p.kind == 'OFF':
            return
        if obj.mode == 'OBJECT':
            workshop.material(layout, obj, live)
        deform = p.kind in {'CLOTH','SOFT_BODY','FRACTURE'}
        if not live:
            if context.mode == 'EDIT_MESH':
                layout.operator('nedo.selection',text='Set Anchor from Vertex').anchor = True
                layout.operator('nedo.selection',text='Pin Selected Vertices').anchor = False
            if p.kind == 'FRACTURE':
                layout.prop(p, 'debris')
            layout.prop(p, 'fixed')
            if p.kind == 'MPM':
                layout.label(text=f'{len(obj.data.vertices):,} particle seeds')
                if obj.data.polygons:
                    message(layout, context, 'Each vertex seeds one particle. Use Fill Volume for a solid.')
            elif obj.modifiers or obj.data.shape_keys:
                message(layout, context, 'Using base vertices. Simulation Copy captures the evaluated shape.')
            if p.kind == 'CLOTH' and not p.fixed:
                if not obj.vertex_groups.get(p.pin_group):
                    message(layout, context, 'Free cloth falls under gravity. Pin an edge above or choose vertices in Edit Mode.')
                if len(obj.data.vertices) <= 4:
                    message(layout, context, 'Use Simulation Copy with subdivision cuts to add bending detail.')
        if p.kind == 'MPM' or (p.kind == 'FRACTURE' and p.debris):
            layout.prop(p, 'material', text='Medium')
        if p.kind != 'RIGID_BODY':
            layout.prop(p, 'elastic')
        if p.kind == 'CLOTH':
            layout.prop(p, 'bend')
        layout.prop(p, 'damping')
        layout.prop(p, 'mass')
        layout.prop(p, 'radius')
        if deform:
            detail = section(layout, 'damage', 'Plasticity & fracture', p.kind != 'FRACTURE')
            if detail:
                detail.prop(p, 'plastic')
                detail.prop(p, 'threshold')
                if not p.threshold:
                    detail.label(text='Tearing disabled')
        if p.kind == 'CLOTH' and (not live or next(
                cfg['pressure'] for cfg,(src,_,_) in zip(operators.job.config['objects'],operators.job.sources)
                if src == obj)):
            layout.prop(p, 'pressure')
            if p.pressure:
                layout.prop(p, 'inflation')
        if not live:
            group = section(layout, 'groups', 'Pinning & vertex groups')
            if group:
                for key in ('pin','mass','stiffness','fracture') if deform else ('pin','mass'):
                    group.prop_search(p, key+'_group', obj, 'vertex_groups')
                if p.kind in {'CLOTH','SOFT_BODY'} and not p.fixed:
                    group.prop(p, 'soft_pin')
            motion = section(layout, 'motion', 'Motion & joints')
            if motion:
                if p.kind == 'RIGID_BODY' and not p.fixed:
                    motion.prop(p, 'spin')
                if p.kind in {'CLOTH','SOFT_BODY','RIGID_BODY'}:
                    motion.prop(p, 'motion')
                motion.prop(p, 'joint')
                if p.joint:
                    motion.prop(p, 'constraint')
                    if p.constraint in {'HINGE','SLIDER'}:
                        motion.prop(p, 'axis')
                    if p.constraint in {'STITCH','DISTANCE'}:
                        motion.prop(p.joint.nedo, 'anchor', text='Target vertex')
                    motion.prop(p, 'collide')
                motion.prop(p, 'anchor')
        pairs = section(layout, 'links', 'Two-way coupling')
        if pairs:
            for key in KINDS:
                row = pairs.row()
                row.prop(p,'link_'+key)
                col = row.column()
                col.enabled = getattr(p,'link_'+key)
                col.prop(p,'gain_'+key)
