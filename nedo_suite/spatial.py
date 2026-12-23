"""Conservative batched overlap queries for swept points and surface contacts."""
import numpy as np


def _order(centers):
    """Interleave 10 bits per axis to group nearby boxes in a linear BVH."""
    origin = centers.min(0)
    scaled = (centers-origin)/np.maximum(centers.max(0)-origin,1e-12)
    x = (scaled*1023).astype(np.uint32)
    for shift,mask in [(16,0x030000ff),(8,0x0300f00f),(4,0x030c30c3),(2,0x09249249)]:
        x = (x | (x << shift)) & mask
    return np.argsort(x[:,0] | (x[:,1]<<1) | (x[:,2]<<2), kind='stable')


def overlaps(lo, hi, lower, upper):
    """Yield (query, target) index vectors in blocks. Never split a query."""
    active = np.flatnonzero(((lo <= upper.max(0)) & (hi >= lower.min(0))).all(1))
    if not len(active):
        return
    n = len(lower)
    if n*len(active) <= 180000:
        keep = np.ones((len(active),n), bool)
        for axis in range(3):
            keep &= lo[active,axis,None] <= upper[:,axis]
            keep &= hi[active,axis,None] >= lower[:,axis]
        i,j = np.nonzero(keep)
        if len(i):
            yield active[i],j
        return
    order = _order(lower+upper)
    levels = [(lower[order],upper[order])]
    while len(levels[-1][0])>1:
        a,b = levels[-1]
        pairs = np.arange(0,len(a),2)
        levels.append((np.minimum.reduceat(a,pairs,axis=0), np.maximum.reduceat(b,pairs,axis=0)))

    def descend(ids):
        i = ids
        j = np.zeros_like(i)
        for a,b in reversed(levels[:-1]):
            i = i.repeat(2)
            j = j.repeat(2)*2
            j[1::2] += 1
            if len(a)%2:
                valid = j<len(a)
                i,j = i[valid],j[valid]
            valid = ((lo[i]<=b[j]) & (hi[i]>=a[j])).all(1)
            if not valid.any():
                return
            i,j = i[valid],j[valid]
            if len(i)>100000 and len(ids)>1:
                middle = len(ids)//2
                yield from descend(ids[:middle])
                yield from descend(ids[middle:])
                return
        yield i,order[j]

    for start in range(0,len(active),4096):
        yield from descend(active[start:start+4096])
