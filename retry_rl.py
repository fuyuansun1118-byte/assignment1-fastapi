"""Second fixed-budget RL attempt, with a demonstrated prompt and fresh evaluation set."""
from pathlib import Path
import json,shutil,random,gc,torch
from datasets import load_dataset
from rlqa.policy import load_tokenizer,load_two_adapters,make_prompt,MAX_PROMPT,MAX_RESPONSE
from rlqa.data import DATA_REVISION
from rlqa.training import evaluate,train_rl

base='models/gpt2_base';run=Path('runs/assignment5-retry');run.mkdir(parents=True,exist_ok=True)
shutil.copytree('models/llm_sft',run/'adapters/sft',dirs_exist_ok=True)
shutil.copytree('reports/llm/data',run/'data',dirs_exist_ok=True)
for name in ['sft_config.json','sft_history.json']:shutil.copy2(Path('reports/llm')/name,run/name)
tokenizer=load_tokenizer(base)
original=json.loads((run/'data/evaluation.json').read_text())
existing_manifest=json.loads((run/'data/manifest.json').read_text())
excluded=set(existing_manifest.get('excluded_attempt1_evaluation_ids', [x['id'] for x in original]))
validation=load_dataset('rajpurkar/squad',revision=DATA_REVISION,split='validation')
order=list(range(len(validation)));random.Random(2027).shuffle(order)
records=[]
for i in order:
 row=validation[i]
 if row['id'] in excluded:continue
 if len(tokenizer.encode(make_prompt(row['context'],row['question'],True),add_special_tokens=False))>MAX_PROMPT:continue
 answers=row['answers']['text']
 if not answers or len(tokenizer.encode(' '+answers[0],add_special_tokens=False))>MAX_RESPONSE-3:continue
 records.append({'id':row['id'],'context':row['context'],'question':row['question'],'answers':answers})
 if len(records)==32:break
assert len(records)==32
(run/'data/evaluation.json').write_text(json.dumps(records,indent=2)+'\n')
manifest=json.loads((run/'data/manifest.json').read_text())
manifest['ids']['evaluation']=[x['id'] for x in records]
if 'selection' in manifest:manifest['training_selection']=manifest.pop('selection')
manifest['evaluation_seed']=2027
manifest['excluded_attempt1_evaluation_ids']=sorted(excluded)
manifest['evaluation_selection']='Fresh official validation records, no attempt-1 IDs, complete demonstrated prompt <=176 tokens; no gold-answer cropping.'
(run/'data/manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
torch.set_num_threads(4)
model=load_two_adapters(base,run/'adapters/sft')
before=evaluate(model,tokenizer,records,'sft')
(run/'evaluation_before.json').write_text(json.dumps(before,indent=2)+'\n')
print('Revised-prompt baseline:',json.dumps(before['summary']),flush=True)
del model;gc.collect()
train_rl(base,run,steps=200,group_size=4,seed=44,lr=0.0003,kl_beta=0.1)
