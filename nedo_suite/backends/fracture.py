import numpy as np
from .rigid import project


def components(n,edges):
    links = [[] for _ in range(n)]
    for i,j in edges:
        links[i].append(j)
        links[j].append(i)
    labels = np.full(n,-1)
    for i in range(n):
        if labels[i]>=0:
            continue
        stack = [i]
        labels[i] = i
        while stack:
            for j in links[stack.pop()]:
                if labels[j]<0:
                    labels[j] = i
                    stack.append(j)
    return labels


def assess(b):
    i,j = b.edges.T
    delta = b.x[i]-b.x[j]
    strain = np.linalg.norm(delta,axis=1)/np.maximum(b.rest,1e-8)-1
    b.stress.fill(0)
    for idx in (i,j):
        np.maximum.at(b.stress,idx,abs(strain)*b.elastic)
    broken = strain*(b.damage[i]+b.damage[j])*.5>b.threshold
    if b.plastic:
        b.rest *= 1+b.plastic*np.sign(strain)*np.maximum(abs(strain)-.05,0)
    if b.threshold<=0 or not broken.any():
        return
    if b.kind=='FRACTURE' and getattr(b,'debris',False):
        # Keep the same masses, positions and velocities, including pinned points.
        b.edges = b.edges[:0]
        b.faces = b.faces[:0]
        b.rest = b.rest[:0]
        b.labels = np.arange(len(b.x))
        b.mask.fill(1)
        b.init_particles()
        return
    if b.kind=='FRACTURE':
        k = np.argmax(np.where(broken,strain,-np.inf))
        side = (b.x-(b.x[i[k]]+b.x[j[k]])*.5)@delta[k]>0
        broken |= (side[i]!=side[j]) & (b.labels[i]==b.labels[i[k]])
    b.mask[b.edges[broken].ravel()] = 1
    if len(b.faces):
        cuts = {tuple(sorted(e)) for e in b.edges[broken]}
        b.faces = b.faces[[all(tuple(sorted((a,c))) not in cuts for a,c in zip(f,np.roll(f,1))) for f in b.faces]]
    b.edges,b.rest = b.edges[~broken],b.rest[~broken]
    b.labels = components(len(b.x),b.edges)
    b.vol = 0
    if b.kind=='FRACTURE' and not b.shards:
        b.shards = True
        b.origin = b.x.copy()


class Fracture:
    def advance(self,b,dt,iterations,network):
        if b.shards:
            b.x += dt*b.v
            for ids in b.groups():
                if not b.pin[ids].any():
                    project(b,ids,network)
        else:
            from .nedo import Deformable
            Deformable().advance(b,dt,iterations,network)
