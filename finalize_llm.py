"""Package actual adapter training/evaluation outputs without the large public base."""
import argparse,json,shutil,hashlib
from pathlib import Path
from rlqa.assets import sha256_file

p=argparse.ArgumentParser();p.add_argument('--run-dir',default='runs/assignment5')
a=p.parse_args();run=Path(a.run_dir);models=Path('models');report=Path('reports/llm')
report.mkdir(parents=True,exist_ok=True)
for name in ['sft','rl']:
    shutil.copytree(run/f'adapters/{name}',models/f'llm_{name}',dirs_exist_ok=True)
for name in ['sft_history.json','rl_history.json','sft_config.json','rl_config.json','evaluation_before.json','evaluation_after.json']:
    shutil.copy2(run/name,report/name)
shutil.copytree(run/'data',report/'data',dirs_exist_ok=True)
before=json.loads((run/'evaluation_before.json').read_text())['summary']
after=json.loads((run/'evaluation_after.json').read_text())['summary']
metadata={'base_model':'openai-community/gpt2','base_revision':'607a30d783dfa663caf39e06633721c8d4cfcd7e',
          'format':'One nonempty answer enclosed in a single pair of double quotation marks.',
          'method':'SQuAD LoRA SFT followed by terminal-reward REINFORCE',
          'adapter_sha256':{k:sha256_file(models/f'llm_{k}/adapter_model.safetensors') for k in ['sft','rl']},
          'evaluation':{'before':before,'after':after}}
(models/'llm_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(json.dumps(metadata,indent=2))
