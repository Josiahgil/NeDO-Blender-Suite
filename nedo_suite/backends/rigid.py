import numpy as np


def project(b,ids,network=None):
    """Mass weighted polar projection. Velocity fit retains angular momentum."""
    if getattr(network, 't', None) is not None:
        from .cuda import rigid_projection
        return rigid_projection(b, ids, network)
    w = b.mass[ids,None]
    def mean(x):
        return (w*x).sum(0)/w.sum()
    center = mean(b.x[ids])
    q = b.origin[ids]-mean(b.origin[ids])
    u,_,vt = np.linalg.svd((q*w).T@(b.x[ids]-center))
    u[:,-1] *= np.linalg.det(u@vt)
    r = q@u@vt
    inertia = (r*w).T@r
    angular = np.cross(r,b.v[ids]*w).sum(0)
    omega = np.linalg.pinv(np.eye(3)*inertia.trace()-inertia)@angular
    b.x[ids] = center+r
    b.v[ids] = mean(b.v[ids])+np.cross(omega,r)


class Rigid:
    def advance(self,b,dt,iterations,network):
        b.x += dt*b.v
        if not b.pin.any():
            project(b,slice(None),network)
