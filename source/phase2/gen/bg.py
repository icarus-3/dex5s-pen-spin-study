"""Randomize sliding coefficients without advancing the common nuisance-parameter RNG."""
from pathlib import Path
import torch
import run
from abc_eval import sha,write_json

def main(a):
    assert a.background=='random' and a.seed==10131 and a.factor=='mass'
    from unitree_dex5s_pen_spin.hand.physics import contact_materials as material
    original=material.pair_coefficients
    seed=a.seed+960317
    def draw(cfg,count,device,*,randomize=False,generator=None):
        # In the nominal condition equal bounds skip two randint calls. Fork only the
        # two extra coefficient draws, preserving subsequent startup randomization.
        if randomize:
            assert generator is None
            generator=torch.Generator(device=device).manual_seed(seed)
            write_json(a.out/'background.json',dict(rng=seed,source=sha(Path(__file__)),
                       buckets=int(cfg.randomization_buckets),n=count))
        return original(cfg,count,device,randomize=randomize,generator=generator)
    material.pair_coefficients=draw
    run.main(a)

if __name__=='__main__': main(run.parse())

