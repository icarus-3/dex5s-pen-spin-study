"""Fast instrumentation test. Verifies external force units in the actual solver.

Only for testing. Does not score any trial and never writes to the formal runs.
"""
import tempfile
from pathlib import Path

import torch
import warp as wp

from abc_eval import CHECKPOINT, context, load_policy
from evaluate import evaluation_config
from isaaclab.app import launch_simulation
from packed_eval import ClipBatch, parser
from pulse_eval import PulseStudy


@torch.no_grad()
def probe():
    args = parser().parse_args()
    assert args.disturbance == 0
    args.num_envs = len(args.clips) * args.per_clip
    args.magnitude = 1.5
    torch.manual_seed(args.seed)
    wp.set_device("cuda:0")
    actor, config = load_policy(CHECKPOINT, "cuda:0")
    cfg = evaluation_config(config, args)
    with tempfile.TemporaryDirectory(prefix="probe-",dir=args.out) as folder, launch_simulation(cfg):
        args.out = Path(folder)
        env = cfg.class_type(cfg, device="cuda:0")
        try:
            ctl = context(env)
            batch = ClipBatch(env, ctl, args)
            test = PulseStudy(ctl, batch)
            duration = 25
            ids = torch.arange(batch.n,device=batch.gpu)
            ix = (test.onset[None,:]+torch.arange(-4,21,device=batch.gpu)[:,None])
            test.force = test.force[ix,ids].clone()
            test.t = duration
            test.onset.fill_(4)
            for k in ("applied","action_dev","prefix_equal","eff_equal","force_in_composer"):
                setattr(test,k,getattr(test,k)[:duration])
            for group in ["O","S1","L1","Y1","S0","L0","Y0"]:
                obs = batch.reset(env)
                test.start(env, group, obs)
                for i in range(duration):
                    a = test.act(env,group,actor,obs,i)
                    out, _, _, _, _ = env.step(a)
                    obs = out["policy"]
                    test.after(env,group,i,ctl.a.processed_action)
                result = test.finish(env,group,args.out)
                if group != "O" and group[0] == "S":
                    assert float(test.action_dev.max()) == 0
                print("PROBE", group, result["solver_max_error_N"],float(test.action_dev.max()))
        finally:
            env.close()


if __name__ == "__main__":
    probe()

