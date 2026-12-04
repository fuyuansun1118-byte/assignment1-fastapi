import argparse
from rlqa.training import train_sft,train_rl

p=argparse.ArgumentParser()
p.add_argument('stage',choices=['sft','rl'])
p.add_argument('--base-dir',required=True)
p.add_argument('--run-dir',default='runs/assignment5')
p.add_argument('--steps',type=int)
a=p.parse_args()
if __name__=='__main__':
    if a.stage=='sft':train_sft(a.base_dir,a.run_dir,steps=a.steps or 256)
    else:train_rl(a.base_dir,a.run_dir,steps=a.steps or 200)
