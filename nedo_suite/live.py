"""Playback events request a solver session. Only the main timer edits Blender data."""
import json
import bpy
from bpy.app.handlers import persistent
from . import operators
from .properties import KINDS

pending = None


def controls(job):
    scene = job.scene
    w = scene.nedo
    objects = []
    for config, (src, _, _) in zip(job.config['objects'], job.sources):
        p = src.nedo
        objects.append(dict(mass=p.mass, bend=p.bend if p.kind=='CLOTH' else 0, damping=p.damping, material=p.material,
                            elastic=p.elastic, radius=p.radius, plastic=p.plastic,
                            threshold=p.threshold, inflation=p.inflation,
                            pressure=p.pressure if config['pressure'] else 0,
                            links={k:getattr(p,'gain_'+k) if getattr(p,'link_'+k) else 0 for k in KINDS}))
    data = dict(gravity=list(w.gravity),iterations=w.preview,passes=w.passes,
                substeps=w.substeps,limit=w.limit,objects=objects,
                grab=job.grab,pull=w.pull,cursor=list(scene.cursor.location))
    tmp = job.root/'control.tmp'
    tmp.write_text(json.dumps(data))
    tmp.replace(job.root/'step.json')


def launch():
    global pending
    scene,pending = pending,None
    if scene and scene==bpy.context.scene and not operators.job:
        try:
            operators.start(scene,True)
            operators.job.timeline = True
        except Exception as exc:
            operators.status = str(exc)
            print('NEDO playback:',exc)


@persistent
def play(scene,*args):
    global pending
    j = operators.job
    if j:
        if j.live and j.scene==scene and not j.ready and not j.error:
            j.timeline = True
            j.pause(False)
        return
    if bpy.context.mode != "OBJECT" or not scene.nedo.autoplay or '_nedo_bake' in scene:
        return
    if any(o.type=='MESH' and o.nedo.kind!='OFF' and not o.hide_get()
           for o in scene.objects if o.name in bpy.context.view_layer.objects):
        pending = scene
        if not bpy.app.timers.is_registered(launch):
            bpy.app.timers.register(launch)


@persistent
def pause(scene,*args):
    global pending
    pending = None
    j = operators.job
    if j and j.live and j.scene==scene and j.timeline and not j.error:
        j.pause(True)
        operators.status = 'Paused • Play to resume'


def hooks(enable):
    global pending
    pending = None
    if not enable and bpy.app.timers.is_registered(launch):
        bpy.app.timers.unregister(launch)
    for group,fn in [(bpy.app.handlers.animation_playback_pre,play),
                     (bpy.app.handlers.animation_playback_post,pause)]:
        if enable:
            group.append(fn)
        elif fn in group:
            group.remove(fn)
