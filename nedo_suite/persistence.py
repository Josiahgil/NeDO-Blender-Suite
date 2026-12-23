"""Keep transient geometry out of saved files. Restore even a paused preview."""
import bpy
from bpy.app.handlers import persistent
from . import operators, bridge


@persistent
def before_save(*args):
    job = operators.job
    if job and not job.ready:
        job.restore()


@persistent
def after_save(*args):
    job = operators.job
    if job and not job.ready and not job.outputs and job.last is not None:
        path = job.root / f'{job.last}.npz'
        if path.is_file():
            bridge.apply_frame(job, path)


def handlers(enable):
    for group, fn in ((bpy.app.handlers.save_pre, before_save),
                      (bpy.app.handlers.save_post, after_save),
                      (bpy.app.handlers.save_post_fail, after_save)):
        if enable:
            group.append(fn)
        elif fn in group:
            group.remove(fn)
