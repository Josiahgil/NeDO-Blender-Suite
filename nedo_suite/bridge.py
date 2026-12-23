import bpy
import numpy as np
from .properties import KINDS


def read(collection,prop,width,dtype='f'):
    buf = np.empty(len(collection)*width,dtype=dtype)
    if len(buf):
        collection.foreach_get(prop,buf)
    return buf.reshape(-1,width)


def snapshot(scene,live,targets=None):
    candidates = scene.objects if targets is None else targets
    moving = [o for o in candidates if o.nedo.motion and o.nedo.kind in {'RIGID_BODY','CLOTH','SOFT_BODY'}]
    if not moving:
        return capture(scene,live,candidates)
    frame,sub = scene.frame_current,scene.frame_subframe
    try:
        scene.frame_set(scene.frame_start)
        cfg,arrays,sources = capture(scene,live,candidates)
        tracks = {sources.index(o):[] for o in moving}
        for f in range(scene.frame_start,scene.frame_end+1):
            scene.frame_set(f)
            for i,track in tracks.items():
                track.append(np.array(sources[i].matrix_world))
        for i,track in tracks.items():
            arrays[f'{i}/track'] = np.array(track)@np.linalg.inv(arrays[f'{i}/matrix'])
        return cfg,arrays,sources
    finally:
        scene.frame_set(frame,subframe=sub)


def capture(scene,live,candidates=None):
    if candidates is None:
        candidates = scene.objects
    w = scene.nedo
    render = scene.render
    cfg = dict(gravity=list(w.gravity),substeps=w.substeps,iterations=w.preview if live else w.iterations,
               passes=w.passes,limit=w.limit,gpu=w.device!='CPU',start=scene.frame_start,end=scene.frame_end,
               dt=render.fps_base/render.fps,live=live,objects=[])
    sources = sorted((o for o in candidates if o.nedo.kind!='OFF'),key=lambda o:o.name)
    if not sources:
        raise ValueError("Assign at least one mesh")
    arrays = {}
    if scene.frame_end < scene.frame_start:
        raise ValueError("Invalid frame range")
    for i,o in enumerate(sources):
        p,m = o.nedo,o.data
        if o.type!='MESH' or o.mode!='OBJECT' or not len(m.vertices) or o.library:
            raise ValueError(f"{o.name} requires a local mesh in Object mode")
        if p.anchor>=len(m.vertices) or (p.joint and (p.joint not in sources or p.joint==o)):
            raise ValueError(f"Invalid joint on {o.name}")
        if o not in list(bpy.context.view_layer.objects):
            raise ValueError(f"{o.name} excluded from view layer")
        links = {k:getattr(p,'gain_'+k) if getattr(p,'link_'+k) else 0 for k in KINDS}
        cfg['objects'].append(dict(name=o.name,debris=p.debris,kind=p.kind,elastic=p.elastic,plastic=p.plastic,
                                   threshold=p.threshold,radius=p.radius,material=p.material,
                                   joint=p.joint.name if p.joint else '',anchor=p.anchor,links=links))
        axis = np.array(p.axis)
        if p.joint:
            if p.constraint not in {'STITCH','DISTANCE'} and (p.kind!='RIGID_BODY' or p.joint.nedo.kind!='RIGID_BODY'):
                raise ValueError(f"{o.name} needs two rigid bodies for this joint")
            if p.constraint in {'HINGE','SLIDER'} and np.linalg.norm(axis)<1e-6:
                raise ValueError("Set a nonzero joint axis")
            if not links[p.joint.nedo.kind] or not getattr(p.joint.nedo,'link_'+p.kind) or not getattr(p.joint.nedo,'gain_'+p.kind):
                raise ValueError(f"Enable two-way coupling for {o.name} and its target")
        cfg['objects'][-1].update(point_mass=p.mass,damping=p.damping,constraint=p.constraint,collide=p.collide,
            axis=(axis/max(np.linalg.norm(axis),1e-9)).tolist(),
            bend=p.bend if p.kind=='CLOTH' else 0, inflation=p.inflation,
            pressure=p.pressure if p.kind=='CLOTH' else 0,
            soft_pin=p.soft_pin if not p.fixed and p.kind in {'CLOTH','SOFT_BODY'} else 0)
        matrix = np.array(o.matrix_world, dtype=float)
        if abs(np.linalg.det(matrix[:3,:3])) < 1e-14:
            raise ValueError(f"{o.name} has a singular transform")
        x = read(m.vertices,'co',3)@matrix[:3,:3].T+matrix[:3,3]
        normals = read(m.vertices,'normal',3)@np.linalg.inv(matrix[:3,:3])
        normals /= np.maximum(1e-10,np.linalg.norm(normals,axis=1,keepdims=True))
        def weights(name,default):
            group = o.vertex_groups.get(name)
            if group is None:
                return np.full(len(x),default,dtype=float)
            return np.array([next((g.weight for g in v.groups if g.group==group.index),0.)
                             for v in m.vertices])
        data = dict(x=x,normals=normals,matrix=matrix,v=np.zeros_like(x),
                    pin=weights(p.pin_group,0)>.5,mass=p.mass*weights(p.mass_group,1).clip(.001),
                    stiff=weights(p.stiffness_group,1),damage=weights(p.fracture_group,1),
                    edges=read(m.edges,'vertices',2,'i').astype('int64'),
                    faces=read(m.loop_triangles,'vertices',3,'i').astype('int64'),
                    seams=np.zeros(len(m.edges),bool))
        if p.fixed:
            data["pin"][:] = True
        for attr in m.attributes:
            if attr.domain=='POINT' and attr.data_type in ('FLOAT','FLOAT_VECTOR','INT','BOOLEAN'):
                vector = attr.data_type=='FLOAT_VECTOR'
                value = read(attr.data,'vector' if vector else 'value',3 if vector else 1,
                             {'INT':'i','BOOLEAN':'?'}.get(attr.data_type,'f'))
                data['attr_'+attr.name] = value
                if attr.name=='nedo_velocity' and vector:
                    data['v'] = value.astype(float)
            if attr.name=='nedo_stitch' and attr.domain=='EDGE' and attr.data_type=='BOOLEAN':
                data['seams'] = read(attr.data,'value',1,'?').ravel()
        if p.kind=='RIGID_BODY':
            data['v'] += np.cross(p.spin,x-np.average(x,0,data['mass']))
        if cfg['objects'][-1]['pressure']:
            from .backends.nedo import volume
            faces = data['faces']
            edges = np.vstack([faces[:,[i,(i+1)%3]] for i in range(3)])
            if (not len(faces) or abs(volume(x,faces)[0])<1e-10 or
                sorted(map(tuple,edges))!=sorted(map(tuple,edges[:,::-1])) or
                len(np.unique(edges,axis=0))!=len(edges)):
                raise ValueError(f"Pressure needs closed, consistently oriented cloth on {o.name}")
        if not all(np.isfinite(a).all() for a in data.values()):
            raise ValueError(f"Nonfinite input on {o.name}")
        arrays.update({f'{i}/{k}':v for k,v in data.items()})
    return cfg,arrays,sources


def geometry(name,x,edges,faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(x.tolist(),edges.tolist(),faces.tolist())
    mesh.update()
    return mesh


def preview_mesh(src,x,edges,faces):
    original = src.data
    if (len(original.vertices)==len(x) and not original.shape_keys and
            len(original.edges)==len(edges) and len(original.loop_triangles)==len(faces)):
        mesh = original.copy()
        mesh.name = 'NEDO'
    else:
        mesh = geometry('NEDO',x,edges,faces)
        for mat in original.materials:
            if mat:
                mesh.materials.append(mat)
    mesh['nedo_faces'] = len(faces)
    mesh['nedo_edges'] = len(edges)
    return mesh


def validate_frame(src, x, v, stress, mask, labels, edges, faces):
    """Check arrays before passing cache data to Blender's mesh APIs."""
    n = len(src.data.vertices)
    if x.shape != (n, 3) or v.shape != x.shape:
        raise ValueError(f"{src.name} vertex count changed. Reset and run again")
    if any(a.shape != (n,) for a in (stress, mask, labels)):
        raise ValueError(f"Invalid cache attributes on {src.name}")
    for indices, width in ((edges, 2), (faces, 3)):
        if (indices.ndim != 2 or indices.shape[1] != width or indices.dtype.kind not in 'iu'
                or (indices.size and (indices.min() < 0 or indices.max() >= n))):
            raise ValueError(f"Invalid cached topology on {src.name}")
    if not all(np.isfinite(a).all() for a in (x, v, stress, mask, labels)):
        raise ValueError(f"Nonfinite cache data on {src.name}")


def apply_frame(job,path):
    from . import preview
    preview.batches.clear()
    with np.load(path,allow_pickle=False) as data:
        for i,(src,hidden,render) in enumerate(job.sources):
            x,v,stress,mask,labels,edges,faces = [data[f'{i}/{k}'] for k in
                ('x','v','stress','mask','labels','edges','faces')]
            validate_frame(src, x, v, stress, mask, labels, edges, faces)
            if i>=len(job.outputs):
                mesh = preview_mesh(src,x,edges,faces)
                out = bpy.data.objects.new('NEDO • '+src.name,mesh)
                job.scene.collection.objects.link(out)
                job.outputs.append(out)
                layer = bpy.context.view_layer
                selected = src.select_get()
                active = layer.objects.active == src
                out.color = src.color
                out.lock_location = out.lock_rotation = out.lock_scale = (True, True, True)
                src.hide_set(True)
                if selected:
                    out.select_set(True)
                if active:
                    layer.objects.active = out
                src.hide_render = True
            out = job.outputs[i]
            if out.mode != 'OBJECT':
                raise ValueError("Return to Object Mode before editing the simulation")
            mesh = out.data
            if mesh.get('nedo_faces',len(mesh.polygons))!=len(faces) or mesh.get('nedo_edges',len(edges))!=len(edges):
                out.data = preview_mesh(src,x,edges,faces)
                if not mesh.users:
                    bpy.data.meshes.remove(mesh)
                mesh = out.data
            mesh['nedo_edges'] = len(edges)
            mesh.vertices.foreach_set('co',x.astype('f').ravel())
            for key,value,typ in [('velocity',v,'FLOAT_VECTOR'),('stress',stress,'FLOAT'),
                                  ('fracture',mask,'FLOAT'),('island',labels,'INT')]:
                name = 'nedo_'+key
                attr = mesh.attributes.get(name)
                if attr and (attr.domain!='POINT' or attr.data_type!=typ):
                    mesh.attributes.remove(attr)
                    attr = None
                attr = attr or mesh.attributes.new(name,typ,'POINT')
                attr.data.foreach_set('vector' if typ=='FLOAT_VECTOR' else 'value',
                                      value.astype('i' if typ=='INT' else 'f').ravel())
            mesh.update()
