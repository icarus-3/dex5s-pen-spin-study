"""Recompute the packaged tables, controller audits and optional report from first-episode data."""
import argparse
import os
import sys
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ.setdefault(k,"1")

import analyze
import diagnostics
import fixed_sequences
import initial_offsets
import mass_analysis
import sensitivity
import stress_analysis
import window_analysis

HERE=Path(__file__).resolve().parent


def run(args):
    if not __debug__:
        raise RuntimeError("Remove -O so all integrity checks run.")
    root,out,logs=args.root,args.out,args.logs
    required=dict(main=6,pulse=1,mechanism=2,gate=2,mass=3,sensitivity=2,stress=1)
    ready=set()
    for phase,n in required.items():
        found=list((root/phase).glob("*/complete.json"))
        if len(found)==n:
            ready.add(phase)
        elif args.partial and phase!="main" and len(found)<n:
            if found:
                print(f"Skipping unfinished {phase} phase ({len(found)}/{n}).")
        else:
            raise ValueError(f"Expected {n} completed {phase} batches, found {len(found)}.")
    analyze.main_run(root,out,args.bootstrap,phases=ready)
    diagnostics.diagnostics(HERE,root,out,logs)
    fixed_sequences.export(root,out)
    fixed_sequences.compare_successes(root,out)
    initial_offsets.export(root,out)
    if "mass" in ready:
        mass_analysis.compare(root,out,logs,args.bootstrap)
    if "sensitivity" in ready:
        sensitivity.compare(root,out,logs,args.bootstrap)
    if "stress" in ready:
        stress_analysis.compare(root,out,logs,args.bootstrap)
    if "pulse" in ready:
        window_analysis.compare(root,out,args.bootstrap,"stress" in ready)
    if args.report:
        if args.partial:
            raise ValueError("--report requires all data.")
        from report import Paper
        args.still=args.art/"case-strip.png"
        args.tables=out
        args.draft=False
        args.out=args.report
        Paper(args).render(args)
    print("All requested analyses passed. Output:",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--logs",type=Path,default=Path("logs"))
    p.add_argument("--out",type=Path,default=Path("tables"))
    p.add_argument("--art",type=Path,default=Path("art"))
    p.add_argument("--bootstrap",type=int,default=10000)
    p.add_argument("--partial",action="store_true",help="Use only finished phases present under --root")
    p.add_argument("--report",type=Path,help="Also create the self-contained HTML research report")
    run(p.parse_args())

