"""Deterministic short-context SQuAD subsets; no answer-centered cropping."""
from pathlib import Path
import json,random,hashlib,os
from datasets import load_dataset
from .policy import make_prompt,MAX_PROMPT,MAX_RESPONSE

DATA_REVISION='7b6d24c440a36b6815f21b70d25016731768db1f'


def prepare_data(tokenizer,output_dir,sft_count=1024,rl_count=128,eval_count=32,seed=42):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    cache=os.environ.get('SQUAD_PARQUET_DIR')
    if cache:
        dataset=load_dataset('parquet',data_files={k:str(Path(cache)/f'{k}.parquet') for k in ['train','validation']})
    else:
        dataset=load_dataset('rajpurkar/squad',revision=DATA_REVISION)
    result={}
    for split,needed in [('train',sft_count+rl_count),('validation',eval_count)]:
        order=list(range(len(dataset[split])));random.Random(seed+(split=='validation')).shuffle(order)
        records=[]
        for i in order:
            row=dataset[split][i]
            prompt='Give the answer enclosed in double quotation marks.\n'+make_prompt(row['context'],row['question'],False)
            # Select by complete prompt length, without using gold answer positions.
            if len(tokenizer.encode(prompt,add_special_tokens=False))>128:continue
            answers=row['answers']['text']
            if not answers or len(tokenizer.encode(' '+answers[0],add_special_tokens=False))>MAX_RESPONSE-3:continue
            records.append({'id':row['id'],'context':row['context'],'question':row['question'],
                            'answers':answers})
            if len(records)==needed:break
        if len(records)<needed:raise ValueError('Not enough eligible examples for the requested subset')
        result[split]=records
    subsets={'sft':result['train'][:sft_count],'rl':result['train'][sft_count:],
             'evaluation':result['validation']}
    for name,rows in subsets.items():
        (output/f'{name}.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    manifest={'dataset':'rajpurkar/squad','revision':DATA_REVISION,'seed':seed,
              'selection':'shuffled complete prompts <=128 tokens; answers <=21 tokens; no gold-answer cropping',
              'counts':{k:len(v) for k,v in subsets.items()},
              'ids':{k:[x['id'] for x in v] for k,v in subsets.items()}}
    assert not set(manifest['ids']['sft']) & set(manifest['ids']['rl'])
    assert not set(manifest['ids']['sft']) & set(manifest['ids']['evaluation'])
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return subsets


def sft_batch(records,tokenizer):
    import torch
    items=[]
    for row in records:
        prefix=tokenizer.encode(make_prompt(row['context'],row['question']),add_special_tokens=False)
        answer=tokenizer.encode(' '+row['answers'][0],add_special_tokens=False)+[tokenizer.eos_token_id]
        ids=prefix+answer;labels=[-100]*len(prefix)+answer
        items.append((ids,labels))
    width=max(len(x[0]) for x in items)
    ids=[];labels=[];mask=[]
    for a,b in items:
        pad=width-len(a)
        ids.append(a+[tokenizer.eos_token_id]*pad);labels.append(b+[-100]*pad)
        mask.append([1]*len(a)+[0]*pad)
    return {'input_ids':torch.tensor(ids),'attention_mask':torch.tensor(mask),
            'labels':torch.tensor(labels)}
