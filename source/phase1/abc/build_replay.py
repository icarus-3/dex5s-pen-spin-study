"""Bundle native Dex5s trajectories and display-only meshes into an offline viewer."""
import argparse
import base64
import gzip
import json
from pathlib import Path
import numpy as np

from analyze import numpy_dict, read, CLIPS

PALM = "right_palm_link"


def unit(q):
    return q / np.linalg.norm(q,axis=-1,keepdims=True).clip(1e-10)


def inv(q):
    return q * np.array([-1,-1,-1,1.0])


def rotate(q, x):
    a, w = q[...,:3], q[...,3:]
    return x + 2*np.cross(a, np.cross(a, x) + w*x)


def mul(q,r):
    a, w = q[...,:3],q[...,3:]
    b, v = r[...,:3],r[...,3:]
    return unit(np.concatenate([a*v+b*w+np.cross(a,b), w*v-(a*b).sum(-1,keepdims=True)],axis=-1))


def compose(x, y):
    r, s = unit(x[...,3:]), unit(y[...,3:])
    return np.concatenate([x[...,:3]+rotate(r,y[...,:3]),mul(r,s)],axis=-1)


def inverse_transform(x):
    r=inv(unit(x[...,3:]))
    return np.concatenate([-rotate(r,x[...,:3]),r],axis=-1)


def fk(mesh, names, q, links):
    # An independent USD kinematics check, also usable on a pilot without direct pose logging.
    pose = {PALM:np.tile([0.,0.,0.,0.,0.,0.,1.], (len(q),1))}
    for _ in range(10):
        for j, name in enumerate(mesh["joint_name"]):
            parent, child = mesh["parent"][j], mesh["child"][j]
            if child in pose or parent not in pose:
                continue
            hinge = np.zeros((len(q),7))
            theta = q[:,names.index(name)]*.5
            hinge[:,3+mesh["axis"][j]]=np.sin(theta)
            hinge[:,6]=np.cos(theta)
            rel = compose(compose(mesh["t0"][j],hinge),inverse_transform(mesh["t1"][j]))
            pose[child] = compose(pose[parent],rel)
        if len(pose) == len(links):
            break
    return np.stack([pose[name] for name in links],axis=1)


def encode(raw):
    return base64.b64encode(gzip.compress(raw,6,mtime=0)).decode("ascii")


def quantize(poses):
    m = np.asarray(poses,dtype="d").copy()
    assert np.isfinite(m).all() and np.max(np.abs(m[...,:3]))<.655
    m[...,3:] = unit(m[...,3:])
    m[...,3:] *= np.where(m[...,6:7]<0,-1.,1.)
    out = np.rint(m*np.array([50000.]*3+[32766.]*4)).astype("<i2")
    # Lossless temporal delta before compression. Viewer reverses modulo 65536.
    return encode(np.diff(out,axis=0,prepend=np.zeros_like(out[:1])).astype("<i2").tobytes())


def shape(v,f,link,rubber):
    v, f = v.astype("d")*1e-5, f.astype("int64")
    n = np.zeros_like(v)
    t = np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    for col in range(3):
        np.add.at(n,f[:,col],t)
    normal = unit(n)
    if np.sum(v*normal)<0:
        normal *= -1
    vb = np.concatenate([np.rint(v*1e5),np.rint(normal*32766)],axis=1).astype("<i2")
    return dict(link=link, rubber=bool(rubber),n=len(vb),data=encode(vb.tobytes()+f.astype("<u2").tobytes()))


def one_trial(where, name, meta, mesh, links, j, allow_fk):
    world = numpy_dict(where/"worlds.npz")
    w = j*meta["per_clip"]
    length = meta["lengths"][j]
    arms = {}
    max_fk, max_angle = 0., 0.
    ref = None
    for g in "ABC":
        folder = where / name / g
        z = numpy_dict(folder/"trials.npz")
        last = int(z["last_tick"][0]) + 1
        trace = numpy_dict(folder/"trace.npz")
        predicted = fk(mesh,meta["joints"],trace["q"][:last,0],links)
        if allow_fk:
            hand = predicted
            pen = trace["pen"][:last,0]
            target = trace["ref_pen"]
        else:
            poses = numpy_dict(folder/"poses.npz")
            assert poses["row"] == 0 and len(poses["body_pose_w"]) == last
            body_names = poses["body_names"].tolist()
            world_pose = poses["body_pose_w"][:,[body_names.index(k) for k in links]].astype("d")
            root = world_pose[:,links.index(PALM):links.index(PALM)+1]
            hand = compose(inverse_transform(root),world_pose)
            max_fk = max(max_fk,float(np.linalg.norm(predicted[:,:,:3]-hand[:,:,:3],axis=-1).max()))
            angle = 2*np.arccos(np.clip(np.abs((predicted[:,:,3:]*hand[:,:,3:]).sum(-1)),0,1))
            max_angle = max(max_angle,float(np.degrees(angle).max()))
            pen = poses["pen_pose_palm"]
            target = poses["target_palm"]
            assert np.allclose(pen,trace["pen"][:last,0])
        assert ref is None or np.allclose(ref,target)
        ref = target
        p_err = np.linalg.norm(pen[:,:3]-ref[:last,:3],axis=1)*100.
        axis = np.array([1.,0.,0.])
        pen_axis = rotate(unit(pen[:,3:].astype("d")),axis)
        ref_axis = rotate(unit(ref[:last,3:].astype("d")),axis)
        tilt = np.degrees(np.arccos(np.clip((pen_axis*ref_axis).sum(-1),-1.,1.)))
        assert np.max(np.abs(p_err - z["pos_cm"][:last,0])) < .0001
        assert np.max(np.abs(tilt - z["tilt_deg"][:last,0])) < .12
        reasons = [lab for key,lab in (("pen_pos_limit","位置超限"),("pen_tilt_limit","倾角超限"),
                   ("dropped","掉笔"),("unstable","数值异常"),("time_out","超时")) if z[key][0]]
        arms[g] = dict(stop=last-1,success=bool(z["success"][0]),reason="、".join(reasons) or "完整通过",
            pos=np.rint(z["pos_cm"][:last,0]*1000).astype(int).tolist(),
            tilt=np.rint(z["tilt_deg"][:last,0]*100).astype(int).tolist(),
            eff=np.rint(trace["eff"][:last,0].astype("d")*10000).astype(int).ravel().tolist(),
            poses=quantize(np.concatenate([hand,pen[:,None,:]],axis=1)))
    print(name,meta["disturbance"],"max FK error (mm,deg)",round(max_fk*1000,5),round(max_angle,5),
          [arms[g]["stop"] for g in "ABC"])
    return dict(c=name[-3:],d=meta["disturbance"],seed=meta["seed"],id=w,mass=float(world["mass_g"][w]),
                length=float(world["length_mm"][w]),diameter=float(world["diameter_mm"][w]),
                frames=length+49,ref=quantize(ref[:,None,:]),arms=arms,
                fk_mm=max_fk*1000,fk_deg=max_angle)


def build(args):
    mesh = numpy_dict(args.mesh)
    links = sorted(set(mesh["links"].tolist()))
    shapes = [shape(mesh[f"v{i}"],mesh[f"f{i}"],links.index(link),rubber)
              for i,(link,rubber) in enumerate(zip(mesh["links"],mesh["rubber"]))]
    cases = []
    for loc in args.batches:
        m=read(loc/"meta.json")
        assert all(g in m["groups"] for g in "ABC")
        for j,name in enumerate(m["clips"]):
            cases.append(one_trial(loc,name,m,mesh,links,j,args.pilot))
    if not args.pilot:
        assert all(x["seed"]==42 for x in cases)
        assert {x["d"] for x in cases} == {0,1}
        assert len(cases)==2*len(CLIPS)
    blob = dict(shapes=shapes,n=len(links),cases=cases,pilot=args.pilot,joints=m["joints"])
    assert all(read(loc/"meta.json")["joints"]==m["joints"] for loc in args.batches)
    if args.tables:
        main=read(args.tables/"summary.json")["main"]
        diag=read(args.tables/"diagnostics.json")
        stats={}
        for case in cases:
            d=case["d"]
            stats.setdefault(str(d),{})
            for c in ("all",case["c"]):
                def matches(r):
                    return r["d"]==d and (c=="all" or r["clip"]=="clip_"+c)
                pair,=[r for r in (main["pairs"] if c=="all" else diag["clip_pairs"])
                       if r["contrast"]=="C-B" and matches(r)]
                detail={r["group"]:[r["successes"],r["trials"],r["survival"]] for r in
                        (main["full"] if c=="all" else main["byclip"]) if matches(r)}
                assert set(detail)==set("ABC")
                assert detail["C"][0]-detail["B"][0]==pair["better"]-pair["worse"]
                stats[str(d)][c]=dict(values=detail,pair=pair)
        blob["stats"]=stats
        blob["seeds"]=sorted(set(v["seed"] for v in main["byseed"]))
    src = Path(__file__).with_name("replay.html").read_text()
    src = src.replace("##METRICS##", Path(__file__).with_name("replay_metrics.js").read_text(encoding="utf-8"))
    data = json.dumps(blob,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    assert src.count("##DATA##")==1
    html = src.replace("##DATA##",data).replace("##LICENSE##", args.license.read_text())
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(html)
    print("BUNDLE",args.out, args.out.stat().st_size)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh",type=Path,required=True)
    ap.add_argument("--license",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--tables",type=Path,help="Show paired population results as well as individual cases")
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("batches",type=Path,nargs="+")
    build(ap.parse_args())

