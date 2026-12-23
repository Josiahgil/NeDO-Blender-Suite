"""Viewport picking and a local damped spring handle for live bodies."""
import time
import bpy
from bpy_extras import view3d_utils
from mathutils import Vector
from . import operators


def pick(job, region, view, xy):
    """Pick the frontmost simulated surface or a point on a particle body."""
    start = view3d_utils.region_2d_to_origin_3d(region, view, xy, clamp=10000)
    direction = view3d_utils.region_2d_to_vector_3d(region, view, xy)
    closest = float('inf')
    result = None
    for number, obj in enumerate(job.outputs):
        if not obj.visible_get() or job.sources[number][0].nedo.fixed:
            continue
        mesh = obj.data
        if mesh.polygons:
            hit, loc, _, face = obj.ray_cast(start, direction)
            if not hit or face < 0:
                continue
            distance = (loc - start).length
            if distance < closest:
                indices = mesh.polygons[face].vertices
                idx = min(indices, key=lambda i:(mesh.vertices[i].co-loc).length_squared)
                closest = distance
                result = number, idx, mesh.vertices[idx].co.copy()
        else:
            from .bridge import read
            import numpy as np
            points = read(mesh.vertices, 'co', 3)
            offsets = points - np.asarray(start)
            depth = offsets @ np.asarray(direction)
            radial = np.linalg.norm(np.cross(offsets, direction), axis=1)
            ids = np.flatnonzero((depth > 0) & (depth < closest) &
                                 (radial <= job.sources[number][0].nedo.radius))
            if len(ids):
                idx = int(ids[np.argmin(depth[ids])])
                closest = depth[idx]
                result = number, idx, Vector(points[idx])
    return result


def begin(job, number, index, position):
    w = job.scene.nedo
    job.grab = dict(body=number, index=index, target=list(position), id=time.monotonic_ns(),
                    radius=w.grab_radius, strength=w.grab_strength)


class NEDO_OT_grab(bpy.types.Operator):
    bl_idname = 'nedo.grab'
    bl_label = 'Grab & Drag'
    bl_description = 'Click and drag the simulated surface. Release to let go. Esc exits the tool'

    def invoke(self, context, event):
        run = operators.job
        if not run or not run.live or not run.outputs or run.error or run.dragging:
            return {'CANCELLED'}
        self.area = context.area
        self.run = run
        self.region = next(r for r in self.area.regions if r.type == 'WINDOW')
        self.view = self.area.spaces.active.region_3d
        self.anchor = None
        run.dragging = True
        context.window.cursor_modal_set('CROSSHAIR')
        self.area.header_text_set("Drag a simulated surface   •   Release to let go   •   Esc to finish")
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def cancel(self, context):
        self.run.grab = None
        self.run.dragging = False
        context.window.cursor_modal_restore()
        try:
            self.area.header_text_set(None)
            self.area.tag_redraw()
        except ReferenceError:
            pass

    def modal(self, context, event):
        job = self.run
        if (operators.job is not job or not job.live or job.error or not job.dragging
                or event.type in {'ESC', 'RIGHTMOUSE', 'WINDOW_DEACTIVATE'}):
            self.cancel(context)
            return {'FINISHED'}
        region = self.region
        xy = (event.mouse_x-region.x, event.mouse_y-region.y)
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and self.anchor is not None:
            job.grab = None
            self.anchor = None
            return {'RUNNING_MODAL'}
        if event.type == 'MOUSEMOVE' and self.anchor is not None and job.grab:
            target = view3d_utils.region_2d_to_location_3d(region, self.view, xy, self.anchor)
            job.grab['target'] = list(target+self.offset)
            self.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            if not (0 <= xy[0] < region.width and 0 <= xy[1] < region.height):
                return {'PASS_THROUGH'}
            if any(r.type in {'UI','TOOLS'} and r.x <= event.mouse_x < r.x+r.width
                   for r in self.area.regions):
                return {'PASS_THROUGH'}
            hit = pick(job, region, self.view, xy)
            if hit:
                number, index, self.anchor = hit
                plane = view3d_utils.region_2d_to_location_3d(region, self.view, xy, self.anchor)
                self.offset = self.anchor-plane
                job.pause(False)
                begin(job, number, index, self.anchor)
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}


def draw_handle(job):
    import gpu
    from gpu_extras.batch import batch_for_shader
    drag = job.grab
    if not drag or drag['body'] >= len(job.outputs):
        return
    obj = job.outputs[drag['body']]
    if drag['index'] >= len(obj.data.vertices):
        return
    origin = obj.data.vertices[drag['index']].co
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    pos = [origin, drag['target']]
    shader.bind()
    shader.uniform_float('color', (1., .48, .05, 1.))
    gpu.state.depth_test_set('NONE')
    gpu.state.point_size_set(10)
    for mode in ('LINES', 'POINTS'):
        batch_for_shader(shader, mode, {'pos':pos}).draw(shader)
