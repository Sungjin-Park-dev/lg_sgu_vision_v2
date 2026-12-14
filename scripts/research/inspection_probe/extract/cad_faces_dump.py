#!/usr/bin/env python3
"""Dump the analytic faces of a STEP file (CAD frame, mm) for eq_extract.py.

Runs in an isolated uv env (OCP needs python 3.12), e.g.
  uv run --no-project --python 3.12 --with cadquery-ocp==7.9.3.1.1 --with numpy \
      python cad_faces_dump.py data/curved_structure/mesh/curved_structure.stp out.json

Per face: surface type and exact parameters (plane / cylinder / sphere: location, axis frame X, Y, Z, radius), whether
the frame is right handed, the face orientation, the sign that turns the parametric normal (dS/du x dS/dv) into the
outward face normal, the parameter bounds, and the trimmed boundary: every wire in order, every edge as its pcurve
(u, v) evaluated at parameters chosen on the 3D edge curve with GCPnts_QuasiUniformDeflection (DEFLECTION mm), plus
the 3D points. The 3D points are checked against S(u, v) (reported as max error). Edge end points (topological
vertices) are kept separately. A fine triangulation of the whole shape is also dumped (for CAD -> mesh alignment).
"""
import sys, json, math
import numpy as np
from OCP.STEPControl import STEPControl_Reader
from OCP.IFSelect import IFSelect_RetDone
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_WIRE, TopAbs_REVERSED
from OCP.TopoDS import TopoDS
from OCP.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve, BRepAdaptor_Curve2d
from OCP.BRepTools import BRepTools, BRepTools_WireExplorer
from OCP.GeomAbs import GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Sphere
from OCP.GCPnts import GCPnts_QuasiUniformDeflection
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRep import BRep_Tool
from OCP.TopLoc import TopLoc_Location
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.GeomLProp import GeomLProp_SLProps

DEFLECTION = 0.01          # mm, chordal deviation of the edge polylines
TYPES = {GeomAbs_Plane: 'plane', GeomAbs_Cylinder: 'cylinder', GeomAbs_Sphere: 'sphere'}


def v3(p):
    return [p.X(), p.Y(), p.Z()]


def frame(ax3):
    X, Y, Z = v3(ax3.XDirection()), v3(ax3.YDirection()), v3(ax3.Direction())
    return dict(origin=v3(ax3.Location()), X=X, Y=Y, Z=Z, direct=bool(ax3.Direct()))


def main(step, out):
    r = STEPControl_Reader()
    assert r.ReadFile(step) == IFSelect_RetDone
    r.TransferRoots()
    shape = r.OneShape()
    faces = []
    face_shapes = []
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    max_err = 0.0
    while ex.More():
        f = TopoDS.Face_s(ex.Current()); ex.Next()
        face_shapes.append(f)
        ad = BRepAdaptor_Surface(f)
        t = ad.GetType()
        rec = dict(id=len(faces), type=TYPES.get(t, f'other:{int(t)}'),
                   reversed=f.Orientation() == TopAbs_REVERSED)
        u0, u1, v0, v1 = BRepTools.UVBounds_s(f)
        rec['uv_bounds'] = [u0, u1, v0, v1]
        rec['u_closed'], rec['v_closed'] = bool(ad.IsUClosed()), bool(ad.IsVClosed())
        if t == GeomAbs_Plane:
            rec.update(frame(ad.Plane().Position()))
        elif t == GeomAbs_Cylinder:
            c = ad.Cylinder(); rec.update(frame(c.Position())); rec['radius'] = c.Radius()
        elif t == GeomAbs_Sphere:
            s = ad.Sphere(); rec.update(frame(s.Position())); rec['radius'] = s.Radius()
        props = GProp_GProps(); BRepGProp.SurfaceProperties_s(f, props)
        rec['area_mm2'] = props.Mass()
        # sign: outward face normal = sign * (dS/du x dS/dv) / |.|, read at the domain middle
        surf = BRep_Tool.Surface_s(f)
        um, vm = (u0+u1)/2, (v0+v1)/2
        lp = GeomLProp_SLProps(surf, um, vm, 1, 1e-9)
        d1u, d1v = np.array(v3(lp.D1U())), np.array(v3(lp.D1V()))
        nat = np.cross(d1u, d1v)
        sign = -1.0 if rec['reversed'] else 1.0
        rec['normal_sign'] = sign            # face normal = sign * natural normal of the surface
        rec['mid_point'] = v3(lp.Value()); rec['mid_normal'] = (sign*nat/np.linalg.norm(nat)).tolist()
        wires = []
        wex = TopExp_Explorer(f, TopAbs_WIRE)
        while wex.More():
            w = TopoDS.Wire_s(wex.Current()); wex.Next()
            edges = []
            we = BRepTools_WireExplorer(w, f)
            while we.More():
                e = we.Current(); we.Next()
                c3 = BRepAdaptor_Curve(e)
                c2 = BRepAdaptor_Curve2d(e, f)
                a, b = c3.FirstParameter(), c3.LastParameter()
                try:
                    q = GCPnts_QuasiUniformDeflection(c3, DEFLECTION, a, b)
                    ps = [q.Parameter(i) for i in range(1, q.NbPoints()+1)]
                except Exception:
                    ps = list(np.linspace(a, b, 200))
                if len(ps) < 2:
                    ps = [a, b]
                if e.Orientation() == TopAbs_REVERSED:
                    ps = ps[::-1]
                uv = [[c2.Value(p).X(), c2.Value(p).Y()] for p in ps]
                xyz = [v3(c3.Value(p)) for p in ps]
                # check pcurve against 3D curve
                for (uu, vv), P in zip(uv[::max(1, len(uv)//20)], xyz[::max(1, len(uv)//20)]):
                    Q = v3(surf.Value(uu, vv))
                    max_err = max(max_err, float(np.linalg.norm(np.subtract(P, Q))))
                edges.append(dict(uv=uv, xyz=xyz, degenerate=bool(BRep_Tool.Degenerated_s(e)),
                                  curve=int(c3.GetType())))
            wires.append(edges)
        rec['wires'] = wires
        faces.append(rec)
    # adjacency: every edge shared by two faces (indices into `faces`), with sample points of the 3D edge
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.TopExp import TopExp
    from OCP.TopAbs import TopAbs_EDGE
    emap = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, emap)
    adjacency = []
    for i in range(1, emap.Extent()+1):
        e = TopoDS.Edge_s(emap.FindKey(i))
        anc = list(emap.FindFromIndex(i))
        ids = []
        for af in anc:
            for j, fs in enumerate(face_shapes):
                if fs.IsSame(af) and j not in ids:
                    ids.append(j)
        if len(ids) != 2 or BRep_Tool.Degenerated_s(e):
            continue
        c3 = BRepAdaptor_Curve(e)
        a, b = c3.FirstParameter(), c3.LastParameter()
        pts = [v3(c3.Value(a+(b-a)*k/8.)) for k in range(9)]
        adjacency.append(dict(faces=ids, curve=int(c3.GetType()), points=pts, tol_mm=float(BRep_Tool.Tolerance_s(e)),
                              length_mm=float(np.linalg.norm(np.diff(np.array([v3(c3.Value(a+(b-a)*k/64.)) for k in range(65)]), axis=0), axis=1).sum())))
    # triangulation for alignment / verification occlusion
    BRepMesh_IncrementalMesh(shape, 0.05, False, 0.1, True)
    V, T = [], []
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        f = TopoDS.Face_s(ex.Current()); ex.Next()
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        if tri is None:
            continue
        tr = loc.Transformation()
        base = len(V)
        for i in range(1, tri.NbNodes()+1):
            V.append(v3(tri.Node(i).Transformed(tr)))
        for i in range(1, tri.NbTriangles()+1):
            a, b, c = tri.Triangle(i).Get()
            if f.Orientation() == TopAbs_REVERSED:
                b, c = c, b
            T.append([base+a-1, base+b-1, base+c-1])
    json.dump(dict(step=step, deflection_mm=DEFLECTION, pcurve_vs_3d_max_err_mm=max_err, faces=faces,
                   adjacency=adjacency,
                   mesh_vertices=V, mesh_triangles=T), open(out, 'w'))
    print(f'{len(faces)} faces, types {sorted(set(f["type"] for f in faces))}, pcurve/3D max err {max_err:.2e} mm, '
          f'triangulation {len(V)} vertices {len(T)} triangles -> {out}')
    print(f'{len(adjacency)} shared edges: ' + ', '.join(f"{a['faces'][0]}-{a['faces'][1]}" for a in adjacency))
    for f in faces:
        print(f"  face {f['id']:2d} {f['type']:8s} rev={int(f['reversed'])} area {f['area_mm2']:9.1f} mm2 "
              f"r={f.get('radius', float('nan')):7.2f} uv {np.round(f['uv_bounds'], 3).tolist()} "
              f"closed u/v {int(f['u_closed'])}/{int(f['v_closed'])} wires {len(f['wires'])} "
              f"edges {[len(w) for w in f['wires']]} n_mid {np.round(f['mid_normal'], 3).tolist()} direct={f.get('direct')}")


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
