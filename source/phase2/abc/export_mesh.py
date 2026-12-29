"""Read the official USD visual shapes and downsample only the displayed geometry."""
import argparse
from pathlib import Path
import hashlib

import fast_simplification
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from unitree_dex5s_pen_spin.hand.profiles import BETA_20261103 as profile


def export(out):
    assert hashlib.sha256(profile.usd_path.read_bytes()).hexdigest() == profile.usd_sha256
    stage = Usd.Stage.Open(str(profile.usd_path))
    xf = UsdGeom.XformCache()
    data = {}
    names, rubbers, original, reduced = [], [], 0, 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or prim.GetParent().GetName() != "Visuals":
            continue
        link = prim.GetParent().GetParent()
        mesh = UsdGeom.Mesh(prim)
        vertices = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
        matrix = np.array(xf.ComputeRelativeTransform(prim,link)[0])
        vertices = vertices @ matrix[:3,:3] + matrix[3,:3]
        faces = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(-1,3)
        original += len(faces)
        if len(faces)>1100:
            vertices, faces = fast_simplification.simplify(vertices,faces,target_count=max(1050,int(len(faces)*.20)),agg=5.)
        assert np.max(np.abs(vertices)) < .25 and len(vertices) < 65535
        assert faces.min() >= 0 and faces.max() < len(vertices)
        key = len(names)
        names.append(link.GetName())
        rubbers.append("silicone" in prim.GetName().lower())
        data["v%d"%key] = np.rint(vertices*100000).astype("<i2")
        data["f%d"%key] = faces.astype("<u2")
        data["bind%d"%key] = np.array(xf.GetLocalToWorldTransform(link))
        reduced += len(faces)
    assert len(set(names)) == 23
    # Used only as a geometry cross-check against the measured poses.
    joints = [UsdPhysics.RevoluteJoint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    assert len(joints) == 22
    def pose(pos, rot):
        return [*pos,*rot.GetImaginary(),rot.GetReal()]
    data["joint_name"] = [j.GetPrim().GetName() for j in joints]
    data["parent"] = [j.GetBody0Rel().GetTargets()[0].name for j in joints]
    data["child"] = [j.GetBody1Rel().GetTargets()[0].name for j in joints]
    data["axis"] = ["XYZ".index(j.GetAxisAttr().Get()) for j in joints]
    data["t0"] = [pose(j.GetLocalPos0Attr().Get(),j.GetLocalRot0Attr().Get()) for j in joints]
    data["t1"] = [pose(j.GetLocalPos1Attr().Get(),j.GetLocalRot1Attr().Get()) for j in joints]
    out.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out, links=names, rubber=rubbers, usd_sha=profile.usd_sha256, **data)
    print("USD visual geometry", len(names), "meshes",original,"triangles downsampled to", reduced)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    export(parser.parse_args().out)

