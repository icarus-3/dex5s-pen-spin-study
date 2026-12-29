"""Export a NumPy view of the frozen actor for CPU verification and later probes."""
import argparse
from pathlib import Path
import numpy as np
import torch
from abc_eval import CHECKPOINT_SHA,sha,digest
KEYS=['norm.mean','norm.var','norm.count']+[f'net.{i}.{p}' for i in (0,2,4,6) for p in ('weight','bias')]
SHA='67c6abb4fbfa1d8e833e5cc21f46bfd81c647ecd185e445b3e52b261e03a1842'
def export(checkpoint,out):
    assert sha(checkpoint)==CHECKPOINT_SHA
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert list(ckpt['actor_ema'])==KEYS and ckpt['iteration']==16000
    state={k:v.numpy() for k,v in ckpt['actor_ema'].items()}
    assert digest(*state.values())==SHA
    np.savez(out,**state)
    print(sha(out))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    export(a.checkpoint,a.out)
