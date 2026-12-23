from typing import Protocol
import numpy as np
from .nedo import Deformable, volume
from .rigid import Rigid
from .mpm import MPM
from .fracture import Fracture, components


class Backend(Protocol):
    def advance(self,body,dt:float,iterations:int,network)->None: ...


ENGINES: dict[str,Backend] = dict(CLOTH=Deformable(),SOFT_BODY=Deformable(),
                                RIGID_BODY=Rigid(),MPM=MPM(),FRACTURE=Fracture())


class Body:
    def __init__(self,config,arrays):
        vars(self).update(config)
        vars(self).update(arrays)
        # Blender buffers may be float32 while user attributes are float64.
        for field in ("x", "v", "mass", "stiff", "damage"):
            setattr(self, field, np.asarray(getattr(self, field), dtype=np.float64))
        self.origin = self.x.copy()
        n = len(self.x)
        self.shards = False
        self.labels = components(n,self.edges)
        self.mask = np.zeros(n)
        self.stress = np.zeros(n)
        self.rest = np.linalg.norm(self.x[self.edges[:,0]]-self.x[self.edges[:,1]],axis=1)
        self.rest[self.seams] = self.radius*.1
        self.vol = volume(self.x,self.faces)[0]
        if self.kind=='RIGID_BODY' and self.pin.any():
            self.pin[:] = True
        self.goal = self.origin
        self.spring = self.pin.astype(float)*getattr(self,'soft_pin',0.)
        if self.spring.any():
            self.pin[:] = False
        self.frame = 0
        self.bends = None
        self.inv = (~self.pin)/self.mass
        if getattr(self,'bend',0):
            self.build_bends()
        if self.kind=='MPM':
            self.init_particles()

    def build_bends(self):
        opposite = {}
        pairs = []
        for face in self.faces:
            for a,c,d in (face,np.roll(face,1),np.roll(face,2)):
                key = tuple(sorted((a,c)))
                if key in opposite:
                    pairs.append((opposite[key],d))
                opposite[key] = d
        if pairs:
            i,j = np.array(pairs).T
            self.bends = i,j,np.linalg.norm(self.origin[i]-self.origin[j],axis=1)

    def init_particles(self):
        self.kind = 'MPM'
        # A surface may seed particles. Its triangles are not material bonds.
        self.edges = self.edges[:0]
        self.faces = self.faces[:0]
        self.rest = self.rest[:0]
        self.labels = np.arange(len(self.x))
        self.F = np.tile(np.eye(3),(len(self.x),1,1))
        self.C = np.zeros_like(self.F)
        self.J = np.ones(len(self.x))

    def groups(self):
        for i in np.unique(self.labels):
            yield np.flatnonzero(self.labels==i)
