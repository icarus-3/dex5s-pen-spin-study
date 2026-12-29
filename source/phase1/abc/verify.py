"""Independent standard-library checksum and endpoint checks. No extra dependencies."""
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent


def check_files(base):
    f=base/"SHA256SUMS"
    n=0
    for row in f.read_text(encoding="utf-8").splitlines():
        want,rel=row.split("  ",1)
        path=(base/rel).resolve()
        assert base.resolve() in path.parents and path.is_file(),rel
        h=hashlib.sha256()
        with path.open("rb") as fp:
            for block in iter(lambda:fp.read(2**20),b""):
                h.update(block)
        assert want==h.hexdigest(),rel
        n+=1
    print(f"PASS  verified SHA-256 for {n} files")


def boolean(x):
    assert x in ("True","False")
    return x=="True"


def crosscheck(base):
    with (base/"main_trials.csv").open(newline="",encoding="utf-8-sig") as fp:
        paired=defaultdict(dict)
        counters=defaultdict(Counter)
        ids=set()
        total=0
        for z in csv.DictReader(fp):
            s=int(z["seed"])
            d=int(z["d"])
            g=z["group"]
            clip=z["clip"]
            w=int(z["world"])
            row=int(z["row"])
            f=int(z["end_frame"])
            length=int(z["length"])
            assert z["phase"]=="main" and g in "ABC" and d in (0,1)
            assert s in {42,137,2026} and 0<=row<256 and row==w%256
            assert int(z["last_tick"])==f+49 and -49<=f<length
            key=(d,s,w)
            assert g not in paired[key]
            ids.add((s,w,clip,row))
            flags={k:boolean(z[k]) for k in ("pen_pos_limit","pen_tilt_limit","dropped","unstable","terminated","clip_completed","timeout","time_out")}
            failed=any(flags[t] for t in ("pen_pos_limit","pen_tilt_limit","dropped","unstable"))
            assert flags["terminated"]==failed
            assert flags["clip_completed"]==(f==length-1)
            assert flags["timeout"]==(flags["clip_completed"] or flags["time_out"])
            assert flags["timeout"] or failed
            ok=f==length-1 and not failed
            assert ok==boolean(z["success"]) and not flags["unstable"]
            val=1. if ok else max(f,0)/length
            assert math.isclose(val,float(z["survival"]),abs_tol=1e-9)
            assert (f<0)==boolean(z["hold_failure"])
            if g=="A":
                assert float(z["rms_resid_rad"])==0
            if g=="B":
                assert int(z["donor_row"])>=0
            paired[key][g]=ok
            counters[(d,g)].update(n=1,successes=int(ok),survival=val)
            total+=1
    assert total==46080 and len(ids)==7680 and len(paired)==15360
    assert all(set(k)==set("ABC") for k in paired.values())
    summary=json.loads((base/"summary.json").read_text(encoding="utf-8"))["main"]
    for item in sorted(summary["full"],key=lambda q:(q["d"],q["group"])):
        d,g=item["d"],item["group"]
        ct=counters[d,g]
        assert item["trials"]==ct["n"]==7680
        assert item["successes"]==ct["successes"]
        assert abs(item["rate"]-ct["successes"]/ct["n"])<1e-12
        assert abs(item["survival"]-ct["survival"]/ct["n"])<1e-12
        print(f"d{d} {g}    {ct['successes']:4d}/{ct['n']}, full success {item['rate']:.4%}, mean progress {item['survival']:.4%}")
    for v in summary["pairs"]:
        a,b=v["contrast"].split("-")
        diff=Counter(r[a]-r[b] for (d,_,_),r in paired.items() if d==v["d"])
        assert diff[1]==v["better"] and diff[-1]==v["worse"]
        assert abs(v["net"]-(diff[1]-diff[-1])/sum(diff.values()))<1e-12
    print(f"PASS  {total:,} main trial rows, all first endpoints and paired contrasts")


def records(base,name):
    with (base/(name+".csv")).open(newline="",encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def close(a,b,tol=2e-9):
    assert abs(float(a)-float(b))<tol,(a,b)


def tape_check(base):
    expected={z["clip"]:(int(z["selected"]),int(z["ticks"])) for z in records(base,"donors")}
    seen=Counter()
    state={}
    donors={}
    maximum=0.
    for r in records(base,"fixed_sequences"):
        c=r["clip"]
        i,j=divmod(seen[c],22)
        seen[c]+=1
        assert int(r["donor_row"])==expected[c][0]
        assert (int(r["tick"]),int(r["joint_index"]))==(i,j)
        assert int(r["frame"])==i-49
        close(r["time_s"],(i-49)/50)
        name=r["joint"]
        assert donors.setdefault(j,name)==name
        val=float(r["raw_action"])
        assert math.isfinite(val)
        state[c,j]=.7*state.get((c,j),0)+.3*min(.6,max(-.6,.5*val))
        error=abs(float(r["filtered_rad"])-state[c,j])
        assert error<3e-7
        maximum=max(error,maximum)
    assert seen==Counter({c:n*22 for c,(_,n) in expected.items()})
    assert len(set(donors.values()))==22
    print(f"PASS  {sum(seen.values()):,} B joint samples, maximum filter error {maximum:.2g} rad")


def pulse_checks(base,phase,groups):
    stress=phase=="stress"
    primary=[]
    clean=[]
    allrows=[]
    for row in groups.values():
        onset=int(row["O"]["onset_frame"])
        assert all(int(z["onset_frame"])==onset for z in row.values())
        reached=all(int(z["end_frame"])>=onset for z in row.values())
        stable=not any(boolean(z["unstable"]) for z in row.values())
        wins={g:int(boolean(z["success"])) for g,z in row.items()}
        keep=bool(wins["O"]) and reached and (stress or stable)
        assert all(boolean(z["eligible"])==keep for z in row.values())
        if stress or stable:
            allrows.append(wins)
        if keep:
            primary.append(wins)
            if stable:
                clean.append(wins)
    for label,sample in [("eligible",primary),("all_worlds",allrows)]+([("stable",clean)] if stress else []):
        totals=Counter()
        for x in sample:
            totals.update(x)
        for p in records(base,phase+"_"+label):
            m=p["metric"]
            if stress:
                tag=str(round(float(p["g"])*10))
                if len(m)==1:
                    val=totals[m+tag]
                else:
                    pair,op=m.split("_")
                    a,b=pair
                    val=totals[a+tag]-totals[b+tag]
                    if op=="adjusted":
                        val-=totals[a+"0"]-totals[b+"0"]
                    else:
                        assert op=="raw"
            elif m.endswith("_interaction"):
                a,b=m[:2]
                val=(totals[a+"1"]-totals[a+"0"])-(totals[b+"1"]-totals[b+"0"])
            elif m.endswith("cost"):
                val=totals[m[0]+"0"]-totals[m[0]+"1"]
            elif "-" in m:
                a,b=m.split("-")
                val=totals[a]-totals[b]
            else:
                val=totals[m]
            assert int(p["count"])==val and int(p["n"])==len(sample)
            close(p["estimate"],val/len(sample))
    print(f"PASS  {phase} matched sets and sham-adjusted contrasts, {len(primary):,}/{len(allrows):,} eligible")


def supplements(base):
    # Independent recount from the published CSVs. No pandas, NumPy or shared aggregation code.
    if (base/"fixed_sequences.csv").exists():
        tape_check(base)
    experiments={"mechanism":(256,2,set("BCPJRM")),"gate":(128,2,{"B","C","H","Z","Lag","BC","CB"}),
                 "pulse":(128,1,{"O"}|{a+b for a in "LSY" for b in "01"}),
                 "mass":(128,3,set("ABC")),"sensitivity":(256,2,set("ABC")),
                 "stress":(128,1,{"O"}|{a+b for a in "LSY" for b in ("0","15","30","60","120")})}
    for kind,(n,conditions,arms) in experiments.items():
        if not (base/(kind+"_trials.csv")).exists():
            continue
        groups=defaultdict(dict)
        stats=defaultdict(Counter)
        for r in records(base,kind+"_trials"):
            d=float(r.get("target_g",r["d"]))
            g=r["group"]
            w=int(r["world"])
            assert r["phase"]==kind and g in arms and w%n==int(r["row"]) and 0<=w<n*10
            assert g not in groups[d,w]
            f=int(r["end_frame"])
            assert int(r["last_tick"])==f+49
            failed=any(boolean(r[k]) for k in ("pen_pos_limit","pen_tilt_limit","dropped","unstable"))
            assert boolean(r["terminated"])==failed
            ok=f==int(r["length"])-1 and not failed
            assert ok==boolean(r["success"])
            if not boolean(r["unstable"]):
                stats[d,g].update(n=1,k=int(ok))
            groups[d,w][g]=r
        assert len(groups)==n*10*conditions
        for rows in groups.values():
            assert set(rows)==arms
            for fld in ("seed","reset_seed","clip","row","length","mass_g","diameter_mm","length_mm",
                        "com_x_mm","mu_silicone","mu_metal"):
                assert len({p[fld] for p in rows.values()})==1
        if kind in ("pulse","stress"):
            pulse_checks(base,kind,groups)
        if kind=="stress":
            continue
        seen=set()
        for r in records(base,kind+"_full"):
            k=(float(r["target_g"] if "target_g" in r else r["d"]),r["group"])
            assert k not in seen
            seen.add(k)
            counts=stats[k]
            assert counts["n"]==int(r["trials"]) and counts["k"]==int(r["successes"])
            close(r["rate"],counts["k"]/counts["n"])
        assert set(stats)==seen
        if kind!="pulse":
            for p in records(base,kind+"_pairs"):
                d=float(p["target_g"] if "target_g" in p else p["d"])
                a,b=p["contrast"].split("-")
                dif=Counter(int(boolean(x[a]["success"]))-int(boolean(x[b]["success"]))
                            for (level,w),x in groups.items() if level==d
                            and not boolean(x[a]["unstable"]) and not boolean(x[b]["unstable"]))
                assert int(p["better"])==dif[1] and int(p["worse"])==dif[-1]
                assert int(p["n_pairs"])==sum(dif.values())
                close(p["net"],(dif[1]-dif[-1])/sum(dif.values()))
        print(f"PASS  {kind} endpoints and totals for {len(groups)*len(arms):,} first episodes")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables",type=Path,help="Only check CSV and summary in this directory")
    args=p.parse_args()
    if not args.tables:
        check_files(ROOT)
    crosscheck(args.tables or ROOT/"tables")
    supplements(args.tables or ROOT/"tables")

