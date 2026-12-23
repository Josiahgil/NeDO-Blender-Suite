"""Blender extension entry point."""
from contextlib import ExitStack
import importlib
import sys


def _refresh_package():
    # Blender can reload only the entry point after replacing an extension.
    # The old package has been unregistered, but child modules can survive
    # both in sys.modules and as attributes of the reloaded parent.
    prefix = __package__ + "."
    importlib.invalidate_caches()
    for name in tuple(sys.modules):
        if name.startswith(prefix):
            sys.modules.pop(name, None)
    for key, value in tuple(globals().items()):
        if getattr(value, "__name__", None) == prefix + key:
            globals().pop(key, None)


_refresh_package()



_cleanup = None


def register():
    """Roll back partial registrations so Blender can retry cleanly."""
    global _cleanup
    if _cleanup is not None:
        return
    import bpy
    from . import grab, live, operators, persistence, preview, properties, runtime, ui, workshop, nodes
    classes = (
        runtime.NEDO_Preferences, properties.World, properties.Assignment,
        workshop.NEDO_OT_mesh, *nodes.CLASSES,
        operators.Action, operators.NEDO_OT_selection, grab.NEDO_OT_grab,
        preview.NEDO_OT_swatch, preview.NEDO_OT_demo, preview.NEDO_OT_pendulum,
        ui.NEDO_PT_world, ui.NEDO_PT_object,
    )
    with ExitStack() as cleanup:
        for cls in classes:
            bpy.utils.register_class(cls)
            cleanup.callback(bpy.utils.unregister_class, cls)
        for owner, props in ((bpy.types.Scene, properties.World),
                             (bpy.types.Object, properties.Assignment)):
            owner.nedo = bpy.props.PointerProperty(type=props)
            cleanup.callback(delattr, owner, 'nedo')
        for handlers, fn in ((bpy.app.handlers.load_pre, operators.reset),
                             (bpy.app.handlers.frame_change_post, operators.playback)):
            handlers.append(fn)
            cleanup.callback(handlers.remove, fn)
        bpy.types.NODE_HT_header.append(nodes.header)
        cleanup.callback(bpy.types.NODE_HT_header.remove, nodes.header)
        live.hooks(True)
        cleanup.callback(live.hooks, False)
        persistence.handlers(True)
        cleanup.callback(persistence.handlers, False)
        preview.install()
        cleanup.callback(preview.remove)
        _cleanup = cleanup.pop_all()


def unregister():
    global _cleanup
    if _cleanup is None:
        return
    import bpy
    from . import operators
    cleanup, _cleanup = _cleanup, None
    with cleanup:
        if bpy.app.timers.is_registered(operators.poll):
            bpy.app.timers.unregister(operators.poll)
        operators.clear(preserve=True)
