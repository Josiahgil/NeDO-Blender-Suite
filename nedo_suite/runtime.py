"""Choose an isolated interpreter without trusting executable paths in a blend."""
from pathlib import Path
import os
import sys

import bpy


class NEDO_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    python: bpy.props.StringProperty(
        name="CUDA Python", subtype='FILE_PATH',
        description="Trusted Python executable with PyTorch CUDA and NumPy. Leave blank for automatic discovery")

    def draw(self, context):
        self.layout.prop(self, 'python')
        self.layout.label(text=interpreter('AUTO')[1])


def interpreter(mode):
    if mode == 'CPU':
        return sys.executable, 'Blender Python'
    addon = bpy.context.preferences.addons.get(__package__)
    choice = (getattr(addon.preferences, 'python', '') if addon else '') or os.getenv('NEDO_PYTHON')
    if choice:
        path = Path(choice).expanduser()
        if path.is_absolute() and path.is_file() and os.access(path, os.X_OK):
            return str(path), 'Custom Python'
        if mode == 'CUDA':
            raise ValueError("Check CUDA Python in NEDO Suite preferences")
        return sys.executable, 'Invalid Python override'
    # Do not resolve the venv symlink. Python uses its parent to find pyvenv.cfg.
    base = Path.home() / '.local' / 'share'
    for folder, label in [('nedo-suite', 'NEDO runtime'), ('fabric-workshop', 'Fabric Workshop runtime')]:
        path = base / folder / 'neural' / 'bin' / 'python'
        if path.is_file() and os.access(path, os.X_OK):
            return str(path), label
    return sys.executable, 'Blender Python'


def mode(world):
    return world.device
