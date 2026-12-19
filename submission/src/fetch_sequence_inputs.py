"""Recover two checksum-pinned inputs from the team's public forecasting branch."""
import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

SOURCE='https://github.com/Sohahossam/deep-learning-course-project.git'
REV='841dfd57fc5d154d3f37040f52292c4f704e6c85'
FILES={
    'visibility_hourly.csv': 'c8ef3fadf00cc3ff68dfad3591a362b9cbb3f17e692102014f15613ea523055c',
    'waverys_hourly.csv': '2f97724e5201ddd21985e133355a7e66ed0260d69fff05e4236a121660395d9a',
}
FOLDER='data/processed'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('data/sequence-inputs'))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if all((args.output/name).is_file() and digest(args.output/name)==sha for name,sha in FILES.items()):
        print('Existing sequence inputs verified.')
        return
    with tempfile.TemporaryDirectory() as t:
        def git(*cmd, **kwargs):
            subprocess.run(['git','-C',t,*cmd],check=True,**kwargs)
        git('init','-q')
        git('remote','add','origin',SOURCE)
        git('fetch','--depth=1','origin',REV)
        git('lfs','install','--local')
        git('sparse-checkout','init','--no-cone')
        git('sparse-checkout','set','/.gitattributes',*(f'/{FOLDER}/{n}' for n in FILES))
        git('checkout','--detach','FETCH_HEAD',
            env={**os.environ,'GIT_LFS_SKIP_SMUDGE':'1'})
        git('lfs','pull','--include='+','.join(f'{FOLDER}/{n}' for n in FILES),'--exclude=')
        for name, sha in FILES.items():
            src=Path(t)/FOLDER/name
            if digest(src)!=sha:
                raise ValueError(f'Checksum mismatch for {name}; verify Git LFS access')
        for name in FILES:
            shutil.copyfile(Path(t)/FOLDER/name,args.output/name)
    print(f'Verified all {len(FILES)} inputs.')


if __name__=='__main__':
    main()
