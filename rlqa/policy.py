"""Local GPT-2 adapters, raw autoregressive generation and completion log-probabilities."""
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import LoraConfig,PeftModel,get_peft_model

BASE_ID='openai-community/gpt2'
BASE_REVISION='607a30d783dfa663caf39e06633721c8d4cfcd7e'
MAX_PROMPT=176
MAX_RESPONSE=24


def make_prompt(context,question,format_instruction=False):
    demonstration=('Answer every question using one quoted answer.\n'
                   'Example:\nContext: The sky is blue.\nQuestion: What color is the sky?\nAnswer: "blue"\n\n') if format_instruction else ''
    return demonstration+f'Context: {context}\nQuestion: {question}\nAnswer:'



def load_tokenizer(base_dir):
    tokenizer=AutoTokenizer.from_pretrained(base_dir,local_files_only=True)
    tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side='left'
    return tokenizer


def base_model(base_dir):
    return AutoModelForCausalLM.from_pretrained(base_dir,local_files_only=True,
                torch_dtype=torch.float32,attn_implementation='sdpa')


def new_sft_model(base_dir):
    config=LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,lora_dropout=0.0,
                      target_modules=['c_attn','c_proj'],bias='none',fan_in_fan_out=True)
    return get_peft_model(base_model(base_dir),config,adapter_name='sft')


def load_two_adapters(base_dir,sft_dir,rl_dir=None,train_rl=False):
    model=PeftModel.from_pretrained(base_model(base_dir),sft_dir,adapter_name='sft',is_trainable=False)
    if rl_dir is not None:
        model.load_adapter(rl_dir,adapter_name='rl',is_trainable=train_rl)
        model.set_adapter('rl')
    return model


def positions(mask):return (mask.long().cumsum(-1)-1).clamp_min(0)


@torch.no_grad()
def rollout(model,tokenizer,prompts,seed=42,max_new_tokens=24,sample=True):
    # Callers use an inference lock for the shared model. fork_rng restores global state.
    model.eval()
    encoded=tokenizer(prompts,return_tensors='pt',padding=True,add_special_tokens=False)
    kwargs=dict(max_new_tokens=max_new_tokens,do_sample=sample,pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,use_cache=True)
    if sample:kwargs.update(temperature=1.0,top_k=0,top_p=1.0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        sequences=model.generate(**encoded,**kwargs)
    prompt_length=encoded['input_ids'].shape[1]
    responses=sequences[:,prompt_length:]
    is_eos=responses.eq(tokenizer.eos_token_id)
    response_mask=(is_eos.long().cumsum(1)-is_eos.long()).eq(0)
    mask=torch.cat((encoded['attention_mask'],response_mask.long()),dim=1)
    texts=tokenizer.batch_decode(responses,skip_special_tokens=True,
                                 clean_up_tokenization_spaces=False)
    return {'input_ids':sequences,'attention_mask':mask,'response_mask':response_mask,
            'prompt_length':prompt_length,'texts':texts}


def response_logits(model,batch):
    output=model(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],
                 position_ids=positions(batch['attention_mask']),use_cache=False,
                 logits_to_keep=batch['response_mask'].shape[1]+1)
    # Last R+1 positions start at prompt_length-1; the last predicts beyond the rollout.
    return output.logits[:,:-1,:]


def response_logprobs(logits,batch):
    logp=logits.log_softmax(-1)
    actions=batch['input_ids'][:,batch['prompt_length']:]
    selected=logp.gather(-1,actions.unsqueeze(-1)).squeeze(-1)
    return selected,logp
