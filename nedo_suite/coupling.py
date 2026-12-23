from itertools import combinations
import numpy as np
from .backends import ENGINES, fracture, rigid
from .sweep import crossings
from .spatial import overlaps
from . import joints, interaction


def collides(a,b):
    return all(src.joint!=dst.name or getattr(src,'collide',True) for src,dst in ((a,b),(b,a)))


def graph(bodies):
    for a,b in combinations(bodies,2):
        gain = a.links[b.kind]*b.links[a.kind]
        if gain>0:
            yield a,b,min(1.,gain**.5)


def exchange(a,i,b,j,w,n,depth,dt,gain,joint=False,swept=False):
    """Point to weighted support. Apply the same impulse with opposite signs."""
    denom = a.inv[i]+(b.inv[j]*w*w).sum()
    if denom<=0:
        return
    relative = a.v[i]-w@b.v[j]
    speed = relative@n
    impulse = -relative if joint else max(0,-speed)*n-.25*(relative-speed*n)
    impulse = (impulse+n*depth*(0 if swept else .15)/dt)*gain/denom
    correction = n*depth*gain*(1 if swept else .8)/denom
    a.v[i] += a.inv[i]*impulse
    a.x[i] += a.inv[i]*correction
    b.v[j] -= (b.inv[j]*w)[:,None]*impulse
    b.x[j] -= (b.inv[j]*w)[:,None]*correction


def closest(i,j,distance,valid):
    """Select one hit per point, resolving exact distance ties by mesh order."""
    ids = np.flatnonzero(valid)
    if not len(ids):
        return ids
    ids = ids[np.lexsort((j[ids],distance[ids],i[ids]))]
    return ids[np.r_[True, np.diff(i[ids])!=0]]


def resolve_hits(a,i,b,j,w,n,depth,dt,gain):
    if not len(i):
        return
    if b.pin.all():
        # With immovable supports each point response is independent, even
        # when a moving collider has a nonzero velocity at its pinned points.
        free = ~a.pin[i]
        i, j, w, n, depth = (values[free] for values in (i,j,w,n,depth))
        relative = a.v[i]-np.einsum('ij,ijk->ik',w,b.v[j])
        speed = np.einsum('ij,ij->i',relative,n)
        impulse = (np.maximum(0,-speed)+.15*depth/dt)[:,None]*n-.25*(relative-speed[:,None]*n)
        a.v[i] += gain*impulse
        a.x[i] += (.8*gain*depth)[:,None]*n
    else:
        # Keep ordered velocity updates for shared, finite-mass supports.
        for point,ids,weight,direction,delta in zip(i,j,w,n,depth):
            exchange(a,point,b,ids,weight,direction,delta,dt,gain)


def contacts(a,b,dt,gain):
    radius = a.radius+b.radius
    if np.any(a.x.min(0)>b.x.max(0)+radius) or np.any(b.x.min(0)>a.x.max(0)+radius):
        return
    lo,hi = a.x-radius, a.x+radius
    hit = np.zeros(len(a.x),bool)
    if len(b.faces) and b.kind!='MPM':
        A,B,C = b.x[b.faces.T]
        u,v = B-A,C-A
        normal = np.cross(u,v)
        area = np.linalg.norm(normal,axis=1)
        scale = np.maximum(area[:,None],1e-14)
        normal /= scale
        dual_u = np.cross(v,normal)/scale
        dual_v = np.cross(normal,u)/scale
        lower,upper = np.minimum(np.minimum(A,B),C),np.maximum(np.maximum(A,B),C)
        for i,j in overlaps(lo,hi,lower,upper):
            r = a.x[i]-A[j]
            d = np.einsum('ij,ij->i',r,normal[j])
            s = np.einsum('ij,ij->i',r,dual_u[j])
            t = np.einsum('ij,ij->i',r,dual_v[j])
            k = closest(i,j,abs(d),(abs(d)<radius)&(area[j]>1e-12)&(s>=0)&(t>=0)&(s+t<=1))
            weights = np.column_stack((1-s[k]-t[k],s[k],t[k]))
            directions = np.where((d[k]>=0)[:,None],normal[j[k]],-normal[j[k]])
            resolve_hits(a,i[k],b,b.faces[j[k]],weights,directions,radius-abs(d[k]),dt,gain)
            hit[i[k]] = True
    remaining = np.flatnonzero(~hit)
    if not len(remaining):
        return
    for indices,j in overlaps(lo[remaining],hi[remaining],b.x,b.x):
        i = remaining[indices]
        delta = a.x[i]-b.x[j]
        dist = np.linalg.norm(delta,axis=1)
        k = closest(i,j,dist,dist<radius)
        directions = delta[k]/np.maximum(dist[k,None],1e-12)
        directions[dist[k]<=1e-12] = (0.,0.,1.)
        resolve_hits(a,i[k],b,j[k,None],np.ones((len(k),1)),directions,radius-dist[k],dt,gain)


def guard(bodies,limit):
    for b in bodies:
        if not np.isfinite(b.x).all() or not np.isfinite(b.v).all():
            raise ValueError('Nonfinite state')
        if np.max(abs(b.x))>1e8 or np.max((b.v*b.v).sum(1))>limit**2:
            raise ValueError('Kinetic energy or position limit exceeded. Increase substeps')


def step(bodies,cfg,network):
    dt = cfg['dt']/cfg['substeps']
    gravity = np.array(cfg['gravity'])
    for sub in range(cfg["substeps"]):
        pairs = list(graph(bodies))
        for b in bodies:
            b.previous = b.x.copy()
            if hasattr(b,'track'):
                last = len(b.track)-1
                f = min(b.frame,last)
                t = (sub+1)/cfg['substeps']
                matrix = (1-t)*b.track[f]+t*b.track[min(f+1,last)]
                b.goal = b.origin@matrix[:3,:3].T+matrix[:3,3]
                b.x[b.pin] = b.goal[b.pin]
            b.v += dt*gravity
            if cfg.get('pull'):
                # Implicit damped cursor spring, integrated before potential gradients.
                k = cfg['pull']
                b.v += dt*(k*(np.asarray(cfg['cursor'])-b.x)-np.sqrt(k)*b.v)/(1+dt*np.sqrt(k)+dt*dt*k)
            interaction.forces(b, dt)
            b.v[b.pin] = 0
            ENGINES[b.kind].advance(b,dt,cfg['iterations'],network)
            b.x[b.pin] = b.goal[b.pin]
            b.v[b.pin] = (b.goal[b.pin]-b.previous[b.pin])/dt
        for a,b,gain in pairs:
            if not collides(a,b):
                continue
            crossings(a,b,dt,gain,exchange)
            crossings(b,a,dt,gain,exchange)
        for _ in range(cfg['passes']):
            for a,b,gain in pairs:
                if collides(a,b) and (b.kind!='MPM' or a.kind=='MPM'):
                    contacts(a,b,dt,gain)
                if collides(a,b) and a.kind!='MPM' and (b.kind=='MPM' or len(a.faces)):
                    contacts(b,a,dt,gain)
                for src,dst in ((a,b),(b,a)):
                    if src.joint==dst.name:
                        joints.solve(src,dst,dt,gain)
            for b in bodies:
                if b.kind=='RIGID_BODY' and not b.pin.any():
                    rigid.project(b,slice(None),network)
                if b.shards:
                    for ids in b.groups():
                        if not b.pin[ids].any():
                            rigid.project(b,ids,network)
                b.x[b.pin] = b.goal[b.pin]
                b.v[b.pin] = (b.goal[b.pin]-b.previous[b.pin])/dt
        guard(bodies,cfg['limit'])
        for b in bodies:
            if b.kind in ('CLOTH','SOFT_BODY','FRACTURE'):
                fracture.assess(b)
    for b in bodies:
        b.frame += 1
