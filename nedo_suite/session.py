"""Run lifecycle, frame delivery and capture. All bpy access runs on the main thread."""
from dataclasses import dataclass
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import bpy
import numpy as np
from . import bridge, runtime


def cache_directory(scene, temporary=False):
    folder = scene.nedo.cache
    if temporary:
        base = Path(tempfile.gettempdir())
    elif folder:
        base = Path(bpy.path.abspath(folder)).resolve()
    elif bpy.data.filepath:
        base = Path(bpy.data.filepath).parent / 'NEDO Cache'
    else:
        base = Path(tempfile.gettempdir())
    if base.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Choose a cache folder outside the extension")
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=__package__.split('.')[-1]+'-', dir=base))


@dataclass
class Session:
    scene: object
    root: Path
    sources: list
    outputs: list
    config: dict
    proc: subprocess.Popen | None = None
    owned: bool = True
    live: bool = False
    ready: bool = False
    paused: bool = False
    timeline: bool = False
    last: int | None = None
    error: str = ''
    device: str = ''
    hardware: str = ''
    reason: str = ''
    kernels: int = 0
    calls: int = 0
    accepted: int = 0
    fps: float = 0
    intervals: int = 0
    elapsed: float = 0
    previous_time: float = 0
    due: float = 0
    waiting: bool = True
    stepping: bool = False
    grab: dict | None = None
    dragging: bool = False
    take: Path | None = None
    count: int = 0
    heartbeat: float = 0

    @property
    def state(self):
        if self.error:
            return 'Failed'
        if self.ready:
            return 'Playback'
        if not self.live:
            return 'Baking'
        if self.paused:
            return 'Paused'
        if self.last is None:
            return 'Starting'
        return 'Recording' if self.take else 'Live'

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=.1)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=.2)

    def restore(self):
        layer = bpy.context.view_layer
        for i, (src, hidden, render) in enumerate(self.sources):
            try:
                src.hide_render = render
                src.hide_set(hidden)
                if i < len(self.outputs):
                    out = self.outputs[i]
                    if out.select_get() and not hidden:
                        src.select_set(True)
                    if layer.objects.active == out:
                        layer.objects.active = src
            except (ReferenceError, RuntimeError):
                continue
        for out in self.outputs:
            try:
                mesh = out.data
                bpy.data.objects.remove(out, do_unlink=True)
                if not mesh.users:
                    bpy.data.meshes.remove(mesh)
            except ReferenceError:
                continue
        self.outputs.clear()

    def play_frame(self):
        if self.ready:
            path = self.root / f'{self.scene.frame_current}.npz'
            if path.is_file():
                bridge.apply_frame(self, path)

    def pause(self, value):
        self.paused = value
        self.stepping = False
        self.previous_time = 0
        self.due = 0
        if value:
            self.grab = None

    def request(self):
        from .live import controls
        controls(self)
        self.waiting = True
        self.due = time.monotonic() + self.config['dt']

    def finish(self):
        records = [[src.name, h, r, out.name]
                   for (src, h, r), out in zip(self.sources, self.outputs)]
        self.scene['_nedo_bake'] = json.dumps([str(self.root), records])
        self.error = ""
        self.ready = True
        self.live = self.paused = self.timeline = self.dragging = False
        self.grab = None
        self.play_frame()

    def record(self):
        if not self.live or self.last is None or self.take:
            raise ValueError("Start a live preview first")
        self.take = cache_directory(self.scene)
        self.count = 0
        try:
            self.capture(self.root / f'{self.last}.npz')
        except Exception:
            shutil.rmtree(self.take, ignore_errors=True)
            self.take = None
            raise
        self.pause(False)

    def capture(self, path):
        number = self.config['start'] + self.count
        target = self.take / f'{number}.npz'
        try:
            os.link(path, target)
        except OSError:
            shutil.copyfile(path, target)
        self.count += 1

    def commit(self):
        if not self.take or self.count < 1:
            raise ValueError("No recorded frames")
        self.stop()
        cfg = dict(self.config, live=False, end=self.config['start'] + self.count-1,
                   recorded=True)
        (self.take/'scene.json').write_text(json.dumps(cfg))
        (self.take/'done').write_text('ok')
        shutil.rmtree(self.root, ignore_errors=True)
        self.root, self.take = self.take, None
        self.config = cfg
        self.last = cfg['end']
        self.scene.frame_set(cfg['start'])
        self.finish()

    def receive(self, packet, now):
        n, self.device, self.calls, self.accepted, self.hardware, self.reason, self.kernels = packet
        if n == self.last:
            return False
        path = self.root / f'{n}.npz'
        bridge.apply_frame(self, path)
        if self.live:
            if self.take:
                self.capture(path)
            if self.last is not None:
                (self.root / f'{self.last}.npz').unlink(missing_ok=True)
            if self.previous_time:
                self.intervals += 1
                self.elapsed += now - self.previous_time
                if self.elapsed >= .4:
                    self.fps = self.intervals / self.elapsed
                    self.elapsed = self.intervals = 0
            self.previous_time = now
            self.waiting = False
            if self.stepping and self.last is not None:
                self.pause(True)
        self.last = n
        return True

    def tick(self):
        now = time.monotonic()
        root = self.root
        if (root/'error').exists():
            raise ValueError((root/'error').read_text().strip().splitlines()[-1])
        if self.live and self.proc.poll() is not None:
            raise ValueError(f"Worker stopped. Check {root/'worker.log'}")
        if self.live and self.paused and not self.stepping and self.last is not None:
            if now >= self.heartbeat:
                (root/'heartbeat').touch()
                self.heartbeat = now + 10
            return False
        changed = False
        if self.waiting and (root/'latest').exists():
            changed = self.receive(json.loads((root/'latest').read_text()), now)
        if self.live:
            if self.take and self.count >= self.config['end'] - self.config['start'] + 1:
                self.commit()
            elif not self.waiting and (self.stepping or (not self.paused and now >= self.due)):
                self.request()
        elif (root/'done').exists():
            if self.last != self.config['end']:
                self.receive(json.loads((root/'latest').read_text()), now)
            self.finish()
        elif self.proc.poll() is not None and not (root/'done').exists():
            raise ValueError("Bake worker stopped. Check worker.log")
        return changed


def launch(scene, live, targets=None):
    cfg, arrays, sources = bridge.snapshot(scene, live, targets)
    mode = runtime.mode(scene.nedo)
    python, label = runtime.interpreter(mode)
    cfg.update(device=mode, gpu=mode!='CPU', runtime=label)
    records = [(o, o.hide_get(), o.hide_render) for o in sources]
    root = cache_directory(scene, temporary=live)
    try:
        np.savez(root/'input.npz', **arrays)
        (root/'scene.json').write_text(json.dumps(cfg))
        with (root/'worker.log').open('w') as log:
            proc = subprocess.Popen([python, '-I', '-B', str(Path(__file__).with_name('worker.py')), str(root)],
                                    stdout=log, stderr=subprocess.STDOUT, cwd=root)
    except Exception:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return Session(scene, root, records, [], cfg, proc=proc, live=live)
