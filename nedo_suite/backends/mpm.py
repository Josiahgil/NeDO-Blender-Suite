import itertools
import numpy as np


OFFSETS = np.array(list(itertools.product(range(3), repeat=3)), dtype=np.int64)


def grid_indices(base):
    """Compact grid nodes without allocating the empty bounding volume."""
    extent = np.ptp(base, axis=0) + 3
    if int(extent[0]) * int(extent[1]) * int(extent[2]) > np.iinfo(np.int64).max:
        nodes = (base[:, None, :] + OFFSETS).reshape(-1, 3)
        return np.unique(nodes, axis=0, return_inverse=True)[1].reshape(-1, 27)
    stride = np.array([extent[1]*extent[2], extent[2], 1], dtype=np.int64)
    key = ((base-base.min(0)) @ stride)[:, None] + OFFSETS @ stride
    return np.unique(key, return_inverse=True)[1].reshape(-1, 27)


class MPM:
    """Quadratic B-spline MLS-MPM with sparse grid and corotated stress."""
    def advance(self,b,dt,iterations,network):
        if getattr(network, "t", None) is not None:
            from .cuda import particles
            return particles(b, dt, network)
        h = 2*b.radius
        X = b.x/h
        base = np.floor(X-.5).astype(int)
        f = X-base
        weights = np.stack((.5*(1.5-f)**2,.75-(f-1)**2,.5*(f-.5)**2))
        F = (np.eye(3)+dt*b.C)@b.F
        u,s,v = np.linalg.svd(F)
        if np.any(np.linalg.det(F)<=0):
            raise ValueError("MPM inversion, increase substeps")
        if b.material=='SAND':
            e = np.log(s)
            dev = e-e.mean(1,keepdims=True)
            limit = np.maximum(0,-.6*e.sum(1,keepdims=True))
            s = np.exp(np.minimum(0,e.mean(1,keepdims=True))+dev*np.minimum(1,limit/(1e-10+np.linalg.norm(dev,axis=1,keepdims=True))))
        else:
            lo,hi = (.975,1.0075) if b.material=='SNOW' else (.93,1.07)
            s = s.clip(lo,hi)
        b.J = (b.J*np.linalg.det(F)/s.prod(1)).clip(.6,1.4)
        b.F = (u*s[:,None,:])@v
        J = s.prod(1)
        mu = {'SNOW':1,'SAND':.7,'MUD':.06}[b.material]
        stress = 2*mu*(b.F-u@v)@b.F.transpose(0,2,1)+(J*(J-1))[:,None,None]*np.eye(3)
        hard = np.exp(5*(1-b.J)) if b.material=='SNOW' else 1
        affine = b.mass[:,None,None]*b.C-4*dt*h*b.elastic*stress*np.asarray(hard).reshape(-1,1,1)
        # Each particle contributes momentum and mass to 27 sparse nodes.
        nodes = grid_indices(base)
        ids = nodes.ravel()
        w = np.ones_like(nodes, dtype=float)
        for axis in range(3):
            w *= weights[:, :, axis].T[:, OFFSETS[:, axis]]
        mass = np.bincount(ids, (b.mass[:, None]*w).ravel())
        d = (OFFSETS-f[:, None, :])*h
        velocity = np.empty((len(mass), 3))
        for axis in range(3):
            p = (b.mass*b.v[:, axis])[:, None] + np.einsum('ni,nki->nk', affine[:, axis], d)
            velocity[:, axis] = np.bincount(ids, (w*p).ravel()) / np.maximum(mass, 1e-16)
        gathered = velocity[nodes] * w[:, :, None]
        b.v = gathered.sum(1)
        b.C = (4/h**2) * np.einsum('nki,nkj->nij', gathered, d)
        b.x += dt*b.v
