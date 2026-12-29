"""Validate all replay cases against the raw arrays, independently of browser state."""
import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np
from analyze import CLIPS, read, numpy_dict
from build_replay import fk, unit


def inflate(s):
    return gzip.decompress(base64.b64decode(s,validate=True))


def decode(s,t,n):
    delta=np.frombuffer(inflate(s),dtype="<i2").reshape(t,n,7)
    x=delta.cumsum(axis=0,dtype=np.int64).astype("<i2").astype(float)
    x[:,:,:3]/=50000
    x[:,:,3:]=unit(x[:,:,3:]/32766)
    return x


def mismatch(a,b):
    assert a.shape==b.shape
    xyz=np.linalg.norm(a[...,:3]-b[...,:3],axis=-1)*1000.
    qa,qb=unit(a[...,3:].astype(float)),unit(b[...,3:].astype(float))
    d=np.abs((qa*qb).sum(axis=-1)).clip(0,1)
    angle=np.degrees(2*np.arccos(d))
    return float(xyz.max()),float(angle.max())


def verify(html,root,mesh,tables):
    src=html.read_text(encoding="utf-8")
    data=json.loads(src.split('<script id="bundle" type="application/json">',1)[1].split('</script>',1)[0])
    assert "##DATA##" not in src and "##METRICS##" not in src
    assert not data["pilot"] and len(data["cases"])==20 and data["n"]==23
    assert data["seeds"]==[42,137,2026] and len(data["joints"])==22
    assert {(int(x["d"]),x["c"]) for x in data["cases"]}=={(d,c[-3:]) for d in (0,1) for c in CLIPS}
    art=numpy_dict(mesh)
    names=sorted(set(art["links"].tolist()))
    assert len(data["shapes"])==len(art["links"])==44
    for i,shape in enumerate(data["shapes"]):
        coords=np.frombuffer(inflate(shape["data"]),dtype="<i2")
        faces=np.frombuffer(inflate(shape["data"]),dtype="<u2",offset=shape["n"]*12).reshape(-1,3)
        pos=coords[:shape["n"]*6].reshape(-1,6)[:,:3]
        assert np.array_equal(pos,art[f"v{i}"])
        assert np.array_equal(faces,art[f"f{i}"]) and faces.max()<len(pos)
        assert names[shape["link"]]==art["links"][i]
    main=read(tables/"summary.json")["main"]
    diag=read(tables/"diagnostics.json")
    errors=[]
    for case in data["cases"]:
        assert case["seed"]==42
        d=case["d"]
        wh=root/"main"/f"s42_d{d}"
        info=read(wh/"meta.json")
        c="clip_"+case["c"]
        idx=CLIPS.index(c)
        assert info["joints"]==data["joints"]
        assert case["id"]==idx*256 and case["frames"]==info["lengths"][idx]+49
        world=numpy_dict(wh/"worlds.npz")
        for x,y in (("mass","mass_g"),("diameter","diameter_mm"),("length","length_mm")):
            assert case[x]==world[y][idx*256]
        ref=decode(case["ref"],case["frames"],1)[:,0]
        for g in "ABC":
            arm=case["arms"][g]
            folder=wh/c/g
            z=numpy_dict(folder/"trials.npz")
            tr=numpy_dict(folder/"trace.npz")
            p=numpy_dict(folder/"poses.npz")
            last=int(z["last_tick"][0])+1
            assert arm["success"]==bool(z["success"][0]) and arm["stop"]+1==last
            samples=decode(arm["poses"],last,data["n"]+1)
            expected=fk(art,info["joints"],tr["q"][:last,0],names)
            errors.extend((mismatch(samples[:,:-1],expected),mismatch(samples[:,-1],p["pen_pose_palm"]),
                           mismatch(ref,p["target_palm"])))
            assert np.max(np.abs(np.asarray(arm["eff"]).reshape(last,22)/1e4-tr["eff"][:last,0])) < .0000501
            assert np.max(np.abs(np.asarray(arm["pos"])/1e3-z["pos_cm"][:last,0])) < .000501
            assert np.max(np.abs(np.asarray(arm["tilt"])/100-z["tilt_deg"][:last,0])) < .00501
        for k in [case["c"],"all"]:
            def select(r):
                return r["d"]==d and (k=="all" or r["clip"]==c)
            data_rows=main["full" if k=="all" else "byclip"]
            pairs=main["pairs"] if k=="all" else diag["clip_pairs"]
            context=data["stats"][str(d)][k]
            for rec in (r for r in data_rows if select(r)):
                assert context["values"][rec["group"]]==[rec["successes"],rec["trials"],rec["survival"]]
            rec,=[r for r in pairs if r["contrast"]=="C-B" and select(r)]
            assert rec==context["pair"]
    mm,deg=np.max(errors,axis=0)
    assert mm<.02 and deg<.01
    print(f"PASS  20 matched cases, 60 endpoints and 44 meshes, all 22 residuals, reference and trial metrics.")
    print(f"Worst display error vs USD kinematics and recorded pen/target: {mm:.6f} mm, {deg:.6f} deg.")
    print("PASS  Embedded trial counts, averages and pair intervals match the full three-seed results.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--html",type=Path,default=Path("report/Dex5s-replay.html"))
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--mesh",type=Path,default=Path("art/hand.npz"))
    p.add_argument("--tables",type=Path,default=Path("tables"))
    a=p.parse_args()
    verify(a.html,a.root,a.mesh,a.tables)

