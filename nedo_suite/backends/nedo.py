"""Implicit Euler potential with learned search directions and energy backtracking."""
import numpy as np


def volume(x, faces):
    a, b, c = x[faces.T]
    grad = np.zeros_like(x)
    for idx, u, v in zip(faces.T, (b, c, a), (c, a, b)):
        np.add.at(grad, idx, np.cross(u, v) / 6)
    return (a * np.cross(b, c)).sum() / 6, grad


def cell_volumes(x, faces):
    """Centroid fan, intended for star-shaped closed shells."""
    a, b, c = (x - x.mean(0))[faces.T]
    return np.einsum('ij,ij->i', a, np.cross(b,c))/6


def cell_gradient(x, faces, pressure):
    a, b, c = (x - x.mean(0))[faces.T]
    grad = np.zeros_like(x)
    for idx, u, v in zip(faces.T, (b,c,a), (c,a,b)):
        np.add.at(grad, idx, pressure[:,None]*np.cross(u,v)/6)
    return grad - grad.mean(0)


class Deformable:
    def advance(self, b, dt, iterations, network):
        if getattr(network, "t", None) is not None:
            from .cuda import deform
            return deform(b, dt, iterations, network)
        x = b.x.copy()
        # Contact impulses enter the next inertial gradient via the predictor.
        target = x + dt * b.v
        history = np.zeros_like(x), np.zeros_like(x), np.full(3, np.log(.0001))
        i, j = b.edges.T
        k = b.elastic * (b.stiff[i] + b.stiff[j]) * .5
        rest = b.rest
        if b.bends is not None and not b.mask.any():
            u,v,length = b.bends
            i,j = np.r_[i,u],np.r_[j,v]
            k = np.r_[k,np.full(len(u),b.bend)]
            rest = np.r_[rest,length]
        inflate = getattr(b,'pressure',0) and abs(b.vol)>1e-10
        inertia = b.mass[:, None] / dt**2
        diagonal = inertia + b.spring[:,None]
        for index in (i, j):
            np.add.at(diagonal[:, 0], index, k)
        handle = getattr(b, 'handle', None)
        if handle is not None:
            ids, destination, strength = handle
            strength = strength[:, None]
            # Limit how far a pointer warp can pull in a single substep.
            displacement = destination - x[ids]
            length = np.linalg.norm(displacement, axis=1, keepdims=True)
            destination = x[ids] + displacement * np.minimum(1., dt*12 / np.maximum(length, 1e-10))
            diagonal[ids] += strength
        free = not (b.pin.any() or b.spring.any() or handle is not None)
        bulk = b.kind == 'SOFT_BODY' and abs(b.vol) > 1e-10

        if bulk:
            rest_volume = cell_volumes(b.origin,b.faces)
            active = abs(rest_volume) > 1e-9
            modulus = np.where(active,b.elastic/np.maximum(abs(rest_volume),1e-9),0.)

        def potential(y, differentiate=False):
            offset = y - target
            d = y[i] - y[j]
            lengths = np.linalg.norm(d, axis=1)
            stretch = lengths - rest
            energy = (inertia * offset**2).sum() + k @ stretch**2
            if differentiate:
                g = inertia * offset
                force = (k * stretch / np.maximum(1e-10, lengths))[:, None] * d
                np.add.at(g, i, force)
                np.add.at(g, j, -force)
            if handle is not None:
                shift = y[ids] - destination
                energy += (strength * shift**2).sum()
                if differentiate:
                    g[ids] += strength * shift
            if b.spring.any():
                shift = y-b.goal
                energy += (b.spring[:,None]*shift**2).sum()
                if differentiate:
                    g += b.spring[:,None]*shift
            if inflate:
                vol,grad = volume(y,b.faces)
                change = vol-b.vol*b.inflation
                scale = b.pressure/abs(b.vol)
                energy += scale*change**2
                if differentiate:
                    g += scale*change*grad
            if bulk:
                change = cell_volumes(y,b.faces) - rest_volume
                pressure = modulus * change
                energy += pressure @ change
                if differentiate:
                    g += cell_gradient(y,b.faces,pressure)
            return (energy, g) if differentiate else energy

        if free:
            x += np.average(target - x, axis=0, weights=b.mass)
        # A small preview budget must not act as a velocity cap. Use the
        # inertial prediction when it reduces total potential, then solve
        # its strain, volume and pin residuals with the learned optimizer.
        target[b.pin] = x[b.pin]
        if potential(target) < potential(x):
            x = target.copy()
        for _ in range(iterations):
            energy, g = potential(x, True)
            g[b.pin] = 0
            if np.max(abs(g), initial=0) < 1e-10:
                break
            proposal, log = network.predict(g, b.edges, b.pin, history)
            for dx in (proposal, -g / diagonal):
                dx[b.pin] = 0
                if free:
                    dx -= np.average(dx, axis=0, weights=b.mass)
                slope = -(dx*g).sum()
                if slope <= 0:
                    continue
                # Scale the learned search direction to this scene's units
                # using a diagonal curvature estimate, then backtrack.
                if dx is proposal:
                    dx *= max(1., slope / max(1e-25, (diagonal*dx*dx).sum()))
                dx *= min(1., b.radius / max(1e-12, np.linalg.norm(dx, axis=1).max()))
                for trial in range(9):
                    if potential(x + dx) < energy:
                        break
                    dx *= .5
                else:
                    continue
                if dx is proposal:
                    network.accepted += 1
                x += dx
                history = g, dx, log
                break
            else:
                break
        b.v = (x - b.x) / dt
        b.x = x
