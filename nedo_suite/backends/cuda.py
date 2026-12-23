"""Torch CUDA substeps. Imported only by the worker when CUDA is selected.

Keep iterative state on device. The substep boundary is the interface with
the shared CPU contacts, joints and topology code.
"""
import numpy as np


def predict(net, grad, history, graph):
    t = net.t
    net.calls += 1
    i, j, degree, count = graph
    prev, step, log = history
    rms = (grad.square().sum() / count).sqrt().clamp_min(1e-25)
    features = t.cat((grad / rms, prev / rms, step / log.exp()), dim=1)
    x = net.head((10*(features/10).tanh()).float(), 'input_encoder')
    z = net.norm(x, 'blocks.0.norm1')
    agg = t.zeros_like(z).index_add_(0, i, z.index_select(0, j))
    x += net.linear(agg / degree, 'blocks.0.projection')
    y = net.linear(net.norm(x, 'blocks.0.norm2'), 'blocks.0.mlp.0')
    y = t.nn.functional.gelu(y)
    h = net.norm(x + net.linear(y, 'blocks.0.mlp.2'), 'output_norm')
    scale = net.head(h.mean(0), 'scale_head')
    log = (log + 2*(scale/2).tanh()-1).clamp(-20, -1)
    return net.head(h, 'direction_head').tanh() * log.exp(), log


def volumes(t, x, faces):
    a, b, c = (x[ids] for ids in faces)
    return (a*t.linalg.cross(b, c)).sum(1)/6


def volume_grad(t, x, faces, pressure):
    a, b, c = (x[ids] for ids in faces)
    g = t.zeros_like(x)
    for ids, p, q in zip(faces, (b,c,a), (c,a,b)):
        g.index_add_(0, ids, t.linalg.cross(p,q) * (pressure/6))
    return g


def deform(b, dt, iterations, net):
    t, upload = net.t, net.array
    x0 = upload(b.x)
    pin = upload(b.pin)[:, None]
    mass = upload(b.mass)[:, None]
    target = x0 + dt * upload(b.v).masked_fill(pin, 0.)
    inertia = mass / dt**2
    edges = upload(b.edges)
    i, j = edges.T
    graph = (t.cat((i,j)), t.cat((j,i)),
             upload(np.maximum(1, np.bincount(b.edges.ravel(), minlength=len(b.x))).astype('f'))[:, None],
             max(1, 3*int((~b.pin).sum())))
    stiff = upload(b.stiff).double()
    k = b.elastic*(stiff[i]+stiff[j])*.5
    rest = upload(b.rest)
    if b.bends is not None and b.bend and not b.mask.any():
        left, right, distance = map(upload, b.bends)
        i, j = t.cat((i,left)), t.cat((j,right))
        k = t.cat((k, t.full_like(distance, b.bend)))
        rest = t.cat((rest, distance))
    spring = upload(b.spring)[:, None]
    diag = inertia + spring
    diag.index_add_(0, i, k[:, None])
    diag.index_add_(0, j, k[:, None])
    goal = upload(b.goal) if b.spring.any() else None
    handle = getattr(b, 'handle', None)
    if handle is not None:
        ids, dest, strength = map(upload, handle)
        strength = strength[:, None]
        delta = dest - x0[ids]
        dest = x0[ids] + delta*(dt*12 / delta.norm(dim=1,keepdim=True).clamp_min(1e-10)).clamp_max(1)
        diag.index_add_(0, ids, strength)
    bulk = b.kind == 'SOFT_BODY' and abs(b.vol)>1e-10
    inflate = getattr(b, 'pressure', 0.) and abs(b.vol)>1e-10
    if bulk or inflate:
        faces = upload(b.faces).T
    if bulk:
        origin = upload(b.origin)
        reference = volumes(t, origin-origin.mean(0), faces)
        modulus = t.where(reference.abs()>1e-9, b.elastic/reference.abs().clamp_min(1e-9), 0.)

    def potential(y, differentiate=False):
        offset = y-target
        d = y[i]-y[j]
        lengths = d.norm(dim=1)
        stretch = lengths-rest
        energy = (inertia*offset.square()).sum() + k @ stretch.square()
        if differentiate:
            g = inertia*offset
            force = d*(k*stretch/lengths.clamp_min(1e-10))[:,None]
            g.index_add_(0,i,force)
            g.index_add_(0,j,-force)
        if handle is not None:
            shift = y[ids]-dest
            energy += (strength*shift.square()).sum()
            if differentiate:
                g.index_add_(0,ids,strength*shift)
        if goal is not None:
            shift = y-goal
            energy += (spring*shift.square()).sum()
            if differentiate:
                g += spring*shift
        if inflate:
            change = volumes(t,y,faces).sum()-b.vol*b.inflation
            factor = b.pressure/abs(b.vol)
            energy += factor*change.square()
            if differentiate:
                g += volume_grad(t,y,faces,factor*change)
        if bulk:
            centered = y-y.mean(0)
            change = volumes(t,centered,faces)-reference
            pressure = modulus*change
            energy += pressure @ change
            if differentiate:
                gv = volume_grad(t,centered,faces,pressure[:,None])
                g += gv-gv.mean(0)
        return (energy, g.masked_fill_(pin, 0.)) if differentiate else energy

    free = not (b.pin.any() or goal is not None or handle is not None)
    x = x0
    if free:
        x = x0 + ((target-x0)*mass).sum(0)/mass.sum()
    x = t.where(potential(target)<potential(x),target,x)
    history = t.zeros_like(x), t.zeros_like(x), x.new_full((3,), np.log(.0001))
    for _ in range(iterations):
        energy, grad = potential(x, True)
        if grad.abs().amax().item()<1e-10:
            break
        proposal, log = predict(net,grad,history,graph)
        for learned, trial in ((True,proposal),(False,-grad/diag)):
            dx = trial.masked_fill(pin, 0.)
            if free:
                dx -= (dx*mass).sum(0)/mass.sum()
            slope = -(dx*grad).sum()
            if slope.item() <= 0:
                continue
            if learned:
                dx *= (slope/(diag*dx.square()).sum().clamp_min(1e-25)).clamp_min(1)
            dx *= (b.radius/dx.norm(dim=1).amax().clamp_min(1e-12)).clamp_max(1)
            for _ in range(9):
                if (potential(x+dx)<energy).item():
                    break
                dx *= .5
            else:
                continue
            net.accepted += int(learned)
            x = x+dx
            history = grad,dx,log
            break
        else:
            break
    b.v = ((x-x0)/dt).cpu().numpy()
    b.x = x.cpu().numpy()
    net.kernels += 1


def particles(b, dt, net):
    """Sparse quadratic MLS-MPM transfers and plastic projection on CUDA."""
    from .mpm import OFFSETS
    t, upload = net.t, net.array
    h = 2*b.radius
    x, v, mass, C = map(upload, (b.x, b.v, b.mass, b.C))
    offsets = upload(OFFSETS)
    base = (x/h-.5).floor().long()
    f = x/h-base
    weights = t.stack((.5*(1.5-f)**2,.75-(f-1)**2,.5*(f-.5)**2))
    eye = t.eye(3,dtype=x.dtype,device=x.device)
    F = (eye+dt*C) @ upload(b.F)
    u, s, vt = t.linalg.svd(F)
    det = t.linalg.det(F)
    if (det<=0).any().item():
        raise ValueError("MPM inversion, increase substeps")
    if b.material == 'SAND':
        e = s.log()
        dev = e-e.mean(1,keepdim=True)
        limit = (-.6*e.sum(1,keepdim=True)).clamp_min(0)
        s = (e.mean(1,keepdim=True).clamp_max(0)+dev*(limit/(1e-10+dev.norm(dim=1,keepdim=True))).clamp_max(1)).exp()
    else:
        s = s.clamp(*((.975,1.0075) if b.material=='SNOW' else (.93,1.07)))
    J = s.prod(1)
    plastic = (upload(b.J)*det/J).clamp(.6,1.4)
    F = (u*s[:,None,:])@vt
    mu = {'SNOW':1,'SAND':.7,'MUD':.06}[b.material]
    stress = 2*mu*(F-u@vt)@F.transpose(1,2)+(J*(J-1))[:,None,None]*eye
    if b.material == 'SNOW':
        stress *= (5*(1-plastic)).exp()[:,None,None]
    affine = mass[:,None,None]*C-4*dt*h*b.elastic*stress
    keys = (base[:,None,:]+offsets).reshape(-1,3)
    nodes, ids = t.unique(keys,dim=0,return_inverse=True)
    w = t.ones((len(x),27),dtype=x.dtype,device=x.device)
    for axis in range(3):
        w *= weights[:,:,axis].T[:,offsets[:,axis]]
    d = (offsets-f[:,None,:])*h
    p = (mass[:,None]*v)[:,None,:]+d@affine.transpose(1,2)
    grid = x.new_zeros((len(nodes),3)).index_add_(0,ids,(w[:,:,None]*p).reshape(-1,3))
    density = x.new_zeros(len(nodes)).index_add_(0,ids,(w*mass[:,None]).flatten())
    grid /= density.clamp_min(1e-16)[:,None]
    gathered = grid[ids].reshape(-1,27,3)*w[:,:,None]
    b.v = gathered.sum(1).cpu().numpy()
    b.C = ((4/h**2)*gathered.transpose(1,2)@d).cpu().numpy()
    b.x += dt*b.v
    b.J, b.F = plastic.cpu().numpy(), F.cpu().numpy()
    net.kernels += 1


def rigid_projection(body, ids, net):
    """Mass-weighted shape matching with angular momentum fit."""
    t, upload = net.t, net.array
    weights = upload(body.mass[ids, None])
    total = weights.sum()

    def mean(x):
        return (weights*x).sum(0)/total

    x = upload(body.x[ids])
    v = upload(body.v[ids])
    rest = upload(body.origin[ids])
    center = mean(x)
    q = rest-mean(rest)
    u, _, vt = t.linalg.svd((q*weights).T @ (x-center))
    u[:, -1] *= t.linalg.det(u@vt)
    r = q @ u @ vt
    cov = (r*weights).T @ r
    momentum = t.linalg.cross(r, v*weights).sum(0)
    inertia = t.eye(3, device=x.device, dtype=x.dtype)*cov.trace()-cov
    omega = t.linalg.pinv(inertia) @ momentum
    body.x[ids] = (center+r).cpu().numpy()
    body.v[ids] = (mean(v)+t.linalg.cross(omega.expand_as(r), r)).cpu().numpy()
    net.kernels += 1
