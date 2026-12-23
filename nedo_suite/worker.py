"""One isolated solver process per scene session. No Blender imports."""
import json
import os
from pathlib import Path
import sys
import time
import traceback
import types

os.environ['OPENBLAS_NUM_THREADS'] = '1'
__package__ = "nedo_suite"
pkg = types.ModuleType(__package__)
pkg.__path__ = [str(Path(__file__).resolve().parent)]
sys.modules[__package__] = pkg

import numpy as np
from .backends import Body
from .backends.network import Network
from .coupling import step
from .interaction import configure

root = Path(sys.argv[1])


def publish(name, data):
    tmp = root / 'publish.tmp'
    tmp.write_text(data)
    tmp.replace(root / name)


def command():
    """Blender authorizes one step at a time. A pause has no queued work."""
    request = root / 'step.json'
    deadline = time.monotonic() + 120
    while not request.exists():
        if time.monotonic() > deadline:
            beat = root / 'heartbeat'
            if not beat.exists() or time.time() - beat.stat().st_mtime > 60:
                raise TimeoutError("Preview consumer inactive")
            deadline = time.monotonic() + 120
        time.sleep(.002)
    data = json.loads(request.read_text())
    request.unlink()
    return data


def run():
    np.seterr(over='raise', invalid='raise', divide='raise')
    cfg = json.loads((root / 'scene.json').read_text())
    bodies = []
    with np.load(root / 'input.npz', allow_pickle=False) as data:
        for i, item in enumerate(cfg['objects']):
            arrays = {k.split('/', 1)[1]:data[k] for k in data.files if k.startswith(f'{i}/')}
            bodies.append(Body(item, arrays))
    net = Network(cfg['gpu'], accelerate=True)
    if cfg.get('device') == 'CUDA' and net.t is None:
        raise RuntimeError(f"CUDA required. {net.reason}. Check CUDA Python in extension preferences")
    frame = cfg['start']
    while cfg['live'] or frame <= cfg['end']:
        if frame > cfg['start']:
            if cfg['live']:
                configure(bodies, cfg, command())
            step(bodies, cfg, net)
        out = {f'{i}/{k}':getattr(b, k) for i, b in enumerate(bodies)
               for k in ('x', 'v', 'stress', 'mask', 'labels', 'edges', 'faces')}
        np.savez(root / 'partial.npz', **out)
        (root / 'partial.npz').replace(root / f'{frame}.npz')
        publish('latest', json.dumps([frame, net.device, net.calls, net.accepted, net.hardware, net.reason, net.kernels]))
        frame += 1
    publish('done', 'ok')


if __name__ == '__main__':
    try:
        run()
    except Exception:
        publish('error', traceback.format_exc())
        raise
