"""Conservative candidate search for vertices crossing moving triangles."""
import numpy as np
from .spatial import overlaps


def plane(triangles, point):
    u, v, w = triangles.transpose(1,0,2)
    n = np.cross(v-u,w-u)
    return ((point-u)*n).sum(1)


def crossings(a, b, dt, gain, exchange):
    if not len(b.faces) or b.kind == 'MPM':
        return
    pad = a.radius + b.radius
    lo = np.minimum(a.previous, a.x)
    hi = np.maximum(a.previous, a.x)
    if (np.any(lo.min(0) > np.maximum(b.previous,b.x).max(0)) or
            np.any(hi.max(0) < np.minimum(b.previous,b.x).min(0))):
        return
    old, new = b.previous[b.faces], b.x[b.faces]
    lower = np.minimum(old, new).min(1)
    upper = np.maximum(old, new).max(1)
    for points, faces in overlaps(lo, hi, lower, upper):
        start = plane(old[faces],a.previous[points])
        end = plane(new[faces],a.x[points])
        crossed = np.flatnonzero(start*end < 0)
        last = -1
        for k in crossed[np.lexsort((faces[crossed], points[crossed]))]:
            i,f = points[k], faces[k]
            if last == i:
                continue
            p = a.previous[i]
            l, r = 0., 1.
            for _ in range(12):
                t = .5*(l+r)
                u,v,w = old[f]*(1-t) + new[f]*t
                q = p*(1-t) + a.x[i]*t - u
                normal = np.cross(v-u,w-u)
                if (q@normal)*start[k] > 0:
                    l = t
                else:
                    r = t
            area = normal@normal
            if area < 1e-20:
                continue
            s = np.cross(q,w-u)@normal/area
            z = np.cross(v-u,q)@normal/area
            weights = np.array([1-s-z,s,z])
            if weights.min() < -1e-7:
                continue
            n = normal*np.sign(start[k])/np.sqrt(area)
            depth = pad - (a.x[i]-weights@b.x[b.faces[f]])@n
            if depth > 0:
                exchange(a,i,b,b.faces[f],weights,n,depth,dt,gain,swept=True)
                last = i
