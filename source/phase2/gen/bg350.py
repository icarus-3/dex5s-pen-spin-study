"""Rescale the solver cross-check only. No simulation or policy parameter is changed."""
from pathlib import Path
import sys,importlib.util,hashlib
if __name__=='__main__':
    h='6ef0a04e3158f6687a9191f8f9927f655a67b037468d25029e71580eec521a79'
    here=Path(__file__).resolve().parent
    path=here/'revisions'/h/'design.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==h
    spec=importlib.util.spec_from_file_location('design',path)
    settings=importlib.util.module_from_spec(spec)
    sys.modules['design']=settings
    spec.loader.exec_module(settings)
    settings.ROOT=here.parent
    import run,bg
    args=run.parse()
    assert args.level==350. and args.out.name=='bg10131_mass350'
    bg.main(args)
