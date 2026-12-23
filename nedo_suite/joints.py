"""Bilateral constraints. Rigid velocities are [linear, angular] in world space."""
import numpy as np


def cross_matrix(v):
    x,y,z = v
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])


def rotation(v):
    angle = np.linalg.norm(v)
    k = cross_matrix(v / max(angle,1e-14))
    return np.eye(3) + np.sin(angle)*k + (1-np.cos(angle))*(k@k)


class Support:
    def __init__(self, b, index, pivot):
        self.body, self.index = b,index
        self.rigid = b.kind == 'RIGID_BODY'
        self.inverse = np.zeros((6,6))
        self.R = np.eye(3)
        self.velocity = np.zeros(6)
        if self.rigid:
            w = b.mass[:,None]
            center = np.average(b.x,0,b.mass)
            origin = np.average(b.origin,0,b.mass)
            r = self.r = b.x-center
            u,_,vt = np.linalg.svd((r*w).T@(b.origin-origin))
            u[:,-1] *= np.linalg.det(u@vt)
            self.R = u@vt
            offset = self.R@(pivot-origin)
            self.point = center+offset
            cov = (r*w).T@r
            inv = np.linalg.pinv(np.eye(3)*cov.trace()-cov)
            self.velocity[:3] = np.average(b.v,0,b.mass)
            self.velocity[3:] = inv@np.cross(r,b.v*w).sum(0)
            if not b.pin.any():
                self.inverse[:3,:3] = np.eye(3)/w.sum()
                self.inverse[3:,3:] = inv
        else:
            self.point = b.x[index]
            self.velocity[:3] = b.v[index]
            self.inverse[:3,:3] = np.eye(3)*b.inv[index]
            offset = np.zeros(3)
        self.J = np.hstack((np.eye(3),-cross_matrix(offset)))

    def apply(self, dx, dv):
        b = self.body
        if self.rigid:
            b.x += dx[:3]+self.r@(rotation(dx[3:])-np.eye(3)).T
            b.v += dv[:3]+np.cross(dv[3:],self.r)
        else:
            b.x[self.index] += dx[:3]
            b.v[self.index] += dv[:3]


def solve(a,b,dt,gain):
    mode = getattr(a,'constraint','STITCH')
    p,q = a.anchor,b.anchor
    pivot = a.origin[p]
    target = pivot if mode in ('BALL','HINGE','WELD','SLIDER') else b.origin[q]
    A,B = Support(a,p,pivot),Support(b,q,target)
    delta = A.point-B.point
    ja,jb = A.J,-B.J
    error = delta
    if mode == 'DISTANCE':
        length = np.linalg.norm(delta)
        rest = np.linalg.norm(pivot-target)
        if rest > 1e-10:
            n = delta/length if length>1e-10 else (pivot-target)/rest
            ja,jb = n[None]@ja,n[None]@jb
            error = np.array([length-rest])
    elif mode in ('HINGE','SLIDER','WELD'):
        axis = B.R@a.axis
        plane = np.eye(3)-np.outer(axis,axis)
        if mode == 'SLIDER':
            ja,jb,error = plane@ja,plane@jb,plane@delta
            jb[:,3:] += plane@cross_matrix(delta)
        rot = A.R@B.R.T
        angular = np.array([rot[2,1]-rot[1,2],rot[0,2]-rot[2,0],rot[1,0]-rot[0,1]])*.5
        allowed = np.eye(3)
        if mode == 'HINGE':
            allowed = plane
            angular = np.cross(axis,A.R@a.axis)
        lock = np.hstack((np.zeros((3,3)),allowed))
        ja,jb = np.vstack((ja,lock)),np.vstack((jb,-lock))
        error = np.r_[error,angular]
    ma,mb = A.inverse@ja.T,B.inverse@jb.T
    effective = gain*np.linalg.pinv(ja@ma+jb@mb,rcond=1e-9)
    position = -effective@error
    impulse = -effective@(ja@A.velocity+jb@B.velocity)
    A.apply(ma@position,ma@impulse)
    B.apply(mb@position,mb@impulse)
