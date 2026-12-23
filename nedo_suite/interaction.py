"""Live controls interpreted on the solver thread, with no Blender dependency."""
import numpy as np


def configure(bodies, cfg, data):
    params = data.pop("objects")
    if len(params) != len(bodies):
        raise ValueError("Object list changed. Reset the preview")
    cfg.update(data)
    for b, values in zip(bodies, params):
        # A fracture-to-particle handoff must not be undone by UI updates.
        for key in ("elastic", "plastic", "radius", "threshold", "links",
                    "pressure", "inflation", "bend", "material", "damping"):
            if key in values:
                setattr(b, key, values[key])
        if b.kind == "CLOTH" and b.bend and b.bends is None and not b.mask.any():
            b.build_bends()
        ratio = values["mass"] / b.point_mass
        if ratio != 1:
            b.mass *= ratio
            b.inv = (~b.pin) / b.mass
            b.point_mass = values["mass"]
        b.handle = None

    grab = data.get("grab")
    if grab:
        b = bodies[grab["body"]]
        index = grab["index"]
        # Keep the same material points for the entire gesture. The initial
        # offsets preserve local shape as the brush moves through space.
        if getattr(b, "gesture", None) != grab["id"]:
            delta = b.x - b.x[index]
            r = np.linalg.norm(delta, axis=1) / grab["radius"]
            ids = np.flatnonzero((r < 1) & ~b.pin)
            weights = (1 - r[ids] ** 2) ** 2
            b.brush = ids, delta[ids], weights
            b.gesture = grab["id"]
        ids, offsets, weights = b.brush
        b.handle = ids, np.asarray(grab["target"]) + offsets, weights * grab["strength"]


def forces(body, dt):
    damping = getattr(body, "damping", 0.)
    if damping:
        body.v *= np.exp(-damping * dt)
    # Deformables use an implicit positional constraint inside the NeDO
    # objective. Only rigid bodies, particles and separated shards need
    # the equivalent velocity impulse before projection.
    if body.kind not in {'MPM', 'RIGID_BODY'} and not body.shards:
        return
    if getattr(body, "handle", None) is None:
        return
    ids, goal, k = body.handle
    # Backward Euler for a critically damped spring. The resulting impulse
    # enters NeDO through its inertial target, including velocity history.
    stiffness = k[:, None]
    velocity = body.v[ids] + dt * stiffness * (goal - body.x[ids])
    body.v[ids] = velocity / (1 + dt * np.sqrt(stiffness))**2
