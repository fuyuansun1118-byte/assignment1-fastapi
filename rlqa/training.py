"""Supervised QA LoRA baseline followed by on-policy terminal-reward REINFORCE."""
from pathlib import Path
import copy,json,random,time
import torch
from peft import get_peft_model_state_dict,set_peft_model_state_dict
from .policy import (new_sft_model,load_two_adapters,load_tokenizer,make_prompt,
                     rollout,response_logits,response_logprobs,MAX_RESPONSE,MAX_PROMPT)
from .data import prepare_data,sft_batch
from .format_reward import terminal_reward,format_metrics,token_f1


def save_adapter(model,name,path):
    path=Path(path);path.mkdir(parents=True,exist_ok=True)
    model.save_pretrained(path,selected_adapters=[name],safe_serialization=True)
    # PEFT saves named adapters under a directory bearing that name.
    return path/name


def evaluate(model,tokenizer,records,adapter,seed=2026,max_new_tokens=MAX_RESPONSE):
    model.set_adapter(adapter);model.eval()
    rows=[]
    for start in range(0,len(records),4):
        group=records[start:start+4]
        prompts=[make_prompt(r['context'],r['question'],True) for r in group]
        batch=rollout(model,tokenizer,prompts,seed+start,max_new_tokens,sample=False)
        for record,text in zip(group,batch['texts']):
            metrics=format_metrics(text)
            f1=max(token_f1(metrics['body'],a) for a in record['answers'])
            rows.append({'id':record['id'],'question':record['question'],'context':record['context'],
                         'references':record['answers'],'raw_output':text,
                         'starts_quote':metrics['starts_quote'],'ends_quote':metrics['ends_quote'],
                         'format_valid':metrics['format_valid'],'answer_token_f1':f1})
    n=len(rows)
    summary={'adapter':adapter,'examples':n,'decoding':'greedy, no top-k/p filtering or format constraints',
             'format_valid_count':sum(r['format_valid'] for r in rows),
             'format_rate':sum(r['format_valid'] for r in rows)/n,
             'starts_quote_rate':sum(r['starts_quote'] for r in rows)/n,
             'ends_quote_rate':sum(r['ends_quote'] for r in rows)/n,
             'answer_token_f1':sum(r['answer_token_f1'] for r in rows)/n}
    return {'summary':summary,'examples':rows}


def train_sft(base_dir,run_dir,steps=256,batch_size=4,seed=42):
    torch.manual_seed(seed);torch.set_num_threads(4)
    run=Path(run_dir);run.mkdir(parents=True,exist_ok=True)
    tokenizer=load_tokenizer(base_dir)
    if (run/'data/sft.json').exists():
        data={k:json.loads((run/f'data/{k}.json').read_text()) for k in ['sft','rl','evaluation']}
    else:data=prepare_data(tokenizer,run/'data',seed=seed)
    model=new_sft_model(base_dir)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=0.0003)
    order=list(range(len(data['sft'])));random.Random(seed).shuffle(order)
    history=[];tick=time.monotonic();model.train()
    for step in range(steps):
        selection=[data['sft'][order[(step*batch_size+i)%len(order)]] for i in range(batch_size)]
        batch=sft_batch(selection,tokenizer)
        optimizer.zero_grad(set_to_none=True)
        loss=model(**batch,use_cache=False).loss
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
        row={'step':step+1,'answer_token_cross_entropy':loss.item()}
        history.append(row)
        if (step+1)%16==0 or step==0:
            print(json.dumps({'stage':'sft',**row,'seconds':round(time.monotonic()-tick,2)}),flush=True)
    path=save_adapter(model,'sft',run/'adapters')
    (run/'sft_history.json').write_text(json.dumps(history,indent=2)+'\n')
    config={'base_model':'openai-community/gpt2','base_revision':'607a30d783dfa663caf39e06633721c8d4cfcd7e',
            'method':'LoRA supervised QA fine-tuning','sft_steps':steps,'batch_size':batch_size,
            'training_examples':len(data['sft']),'learning_rate':0.0003,'seed':seed,
            'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
            'format_supervision':False,'elapsed_seconds':round(time.monotonic()-tick,2)}
    (run/'sft_config.json').write_text(json.dumps(config,indent=2)+'\n')
    before=evaluate(model,tokenizer,data['evaluation'],'sft')
    (run/'evaluation_before.json').write_text(json.dumps(before,indent=2)+'\n')
    print(json.dumps({'stage':'sft_evaluation',**before['summary']}),flush=True)
    return str(path)


def train_rl(base_dir,run_dir,steps=200,group_size=4,seed=43,lr=0.0002,kl_beta=0.05):
    torch.manual_seed(seed);torch.set_num_threads(4)
    run=Path(run_dir);tokenizer=load_tokenizer(base_dir)
    data=json.loads((run/'data/rl.json').read_text())
    model=load_two_adapters(base_dir,run/'adapters/sft')
    config=copy.deepcopy(model.peft_config['sft'])
    config.inference_mode=False
    model.add_adapter('rl',config)
    initial=get_peft_model_state_dict(model,adapter_name='sft')
    set_peft_model_state_dict(model,initial,adapter_name='rl')
    model.set_adapter('rl')
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr)
    model.eval()  # gradients stay enabled, but dropout must match the sampling policy
    history=[];rng=random.Random(seed);tick=time.monotonic()
    for step in range(steps):
        record=data[rng.randrange(len(data))]
        prompt=make_prompt(record['context'],record['question'],True)
        model.set_adapter('rl')
        batch=rollout(model,tokenizer,[prompt]*group_size,seed+step*17,MAX_RESPONSE,sample=True)
        rewards=torch.tensor([terminal_reward(t,record['answers'][0]) for t in batch['texts']])
        # Leave-one-out baseline is independent of each trajectory's sampled actions.
        advantages=rewards-(rewards.sum()-rewards)/(group_size-1)
        model.set_adapter('sft')
        with torch.no_grad():
            reference_logp=response_logits(model,batch).log_softmax(-1)
        model.set_adapter('rl');model.eval()
        logits=response_logits(model,batch)
        selected,logp=response_logprobs(logits,batch)
        mask=batch['response_mask'].float()
        # Fixed-horizon scaling is a constant, rather than a policy-dependent length division.
        pg_loss=-(advantages.detach()*(selected*mask).sum(1)/MAX_RESPONSE).mean()
        kl=(logp.exp()*(logp-reference_logp)).sum(-1)
        mean_kl=(kl*mask).sum()/mask.sum()
        entropy=(-(logp.exp()*logp).sum(-1)*mask).sum()/mask.sum()
        loss=pg_loss+kl_beta*mean_kl-0.001*entropy
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
        optimizer.step()
        row={'step':step+1,'mean_reward':rewards.mean().item(),
             'format_rate':sum(format_metrics(x)['format_valid'] for x in batch['texts'])/group_size,
             'prefix_rate':sum(format_metrics(x)['starts_quote'] for x in batch['texts'])/group_size,
             'kl_to_sft':mean_kl.item(),'loss':loss.item()}
        history.append(row)
        if step==0 or (step+1)%10==0:
            row_print={'stage':'reinforce',**row,'sample':batch['texts'][0],
                       'seconds':round(time.monotonic()-tick,2)}
            print(json.dumps(row_print),flush=True)
            (run/'rl_history.json').write_text(json.dumps(history,indent=2)+'\n')
            save_adapter(model,'rl',run/'adapters')
    path=save_adapter(model,'rl',run/'adapters')
    (run/'rl_history.json').write_text(json.dumps(history,indent=2)+'\n')
    config={'algorithm':'REINFORCE with terminal shaped reward and leave-one-out baseline',
            'steps':steps,'group_size':group_size,'max_new_tokens':MAX_RESPONSE,'learning_rate':lr,
            'kl_beta':kl_beta,'entropy_coefficient':0.001,'seed':seed,'training_examples':len(data),
            'on_policy_sampling':'temperature 1, full vocabulary, no forced tokens, dropout disabled',
            'format_wrapping_at_inference':False,'prompt_template':make_prompt('{context}','{question}',True),
            'max_prompt_tokens':MAX_PROMPT,'elapsed_seconds':round(time.monotonic()-tick,2)}
    (run/'rl_config.json').write_text(json.dumps(config,indent=2)+'\n')
    evaluation=json.loads((run/'data/evaluation.json').read_text())
    after=evaluate(model,tokenizer,evaluation,'rl')
    (run/'evaluation_after.json').write_text(json.dumps(after,indent=2)+'\n')
    print(json.dumps({'stage':'rl_evaluation',**after['summary']}),flush=True)
    return str(path)
