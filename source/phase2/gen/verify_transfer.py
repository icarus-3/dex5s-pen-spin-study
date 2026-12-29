"""Byte-for-byte transport verification, independent of simulation-level assertions."""
import argparse
import hashlib
import csv
import sys
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''): h.update(buf)
    return h.hexdigest()

def export(root,host,include_support=False):
    dst=csv.writer(sys.stdout,lineterminator='\n')
    dst.writerow(['host','path','length','sha256'])
    units=[x.parent for x in sorted((root/'runs').glob('*/complete.json'))]
    if include_support:
        units.extend(root/d for d in ('bank','geometry') if (root/d).is_dir())
    for where in units:
        for f in sorted(where.rglob('*')):
            if not f.is_file() or f.is_symlink() or f.name.startswith('.'):continue
            dst.writerow([host,f.relative_to(root).as_posix(),f.stat().st_size,digest(f)])

def verify(root,inputs,complete=True,save=None):
    entries={}
    counts={};jobs=set();total=0
    for path in inputs:
        with path.open(encoding='utf-8-sig') as f:
            for item in csv.DictReader(f):
                name=item['path']
                ref=root/name
                assert ref.resolve().is_relative_to(root.resolve()) and name not in entries,name
                assert ref.stat().st_size==int(item['length']),name
                assert digest(ref)==item['sha256'],name
                entries[name]=item
                total+=int(item['length'])
                if name.startswith('runs/') and name.endswith('/complete.json'):
                    job=name.split('/')[1]
                    jobs.add(job)
                    counts[item['host']]=counts.get(item['host'],0)+1
    if complete:
        files={path.relative_to(root).as_posix() for path in (root/'runs').rglob('*')
               if path.is_file() and not path.name.startswith('.')}
        expected={name for name in entries if name.startswith('runs/')}
        assert expected==files,(list(expected-files)[:3],list(files-expected)[:3])
    if save:
        with save.open('w',encoding='utf-8',newline='') as f:
            z=csv.DictWriter(f,fieldnames=('host','path','length','sha256'),lineterminator='\n')
            z.writeheader()
            z.writerows(entries[name] for name in sorted(entries))
    print('Verified transfer:',counts,'runs including historical check,',len(entries),'files,',total,'bytes')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--origin',help='Write a CSV to stdout, using a non-identifying site label')
    p.add_argument('--support',action='store_true')
    p.add_argument('--inputs',type=Path,nargs='+')
    p.add_argument('--save',type=Path)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    if not __debug__:raise RuntimeError('Assertions must be enabled.')
    if a.origin:export(a.root,a.origin,a.support)
    else:verify(a.root,a.inputs or [a.root/'meta/transfer.csv'],not a.partial,a.save)

