import argparse
from rlqa.assets import ensure_base

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base-dir',default='models/gpt2_base')
    a=p.parse_args();print(ensure_base(a.base_dir))
