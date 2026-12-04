"""Unit models here are tiny random networks, never substitutes for trained GPT-2."""
import copy
from pathlib import Path
import importlib.util
import torch
from transformers import GPT2Config,GPT2LMHeadModel
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
from fastapi import FastAPI
from fastapi.testclient import TestClient
from rlqa.format_reward import format_metrics,terminal_reward,token_f1
from rlqa.policy import response_logits,response_logprobs
from app.llm_api import router


def test_reward_checks_raw_text_without_repairs():
    assert format_metrics('"Paris"')['format_valid']
    assert format_metrics('  "Paris"  ')['format_valid']
    for s in ['Paris','"Paris','Paris"','""','" "','"a" "b"']:
        assert not format_metrics(s)['format_valid']
    assert terminal_reward('"Paris"','Paris')>terminal_reward('Paris','Paris')
    assert token_f1('The capital of France','capital France')==0.8


def test_only_selected_adapter_receives_policy_gradients():
    torch.set_num_threads(2);torch.manual_seed(7)
    m=get_peft_model(GPT2LMHeadModel(GPT2Config(vocab_size=31,n_positions=64,n_embd=16,n_layer=1,n_head=2)),
        LoraConfig(task_type='CAUSAL_LM',r=2,lora_alpha=4,target_modules=['c_attn','c_proj'],fan_in_fan_out=True),adapter_name='sft')
    c=copy.deepcopy(m.peft_config['sft']);c.inference_mode=False;m.add_adapter('rl',c)
    set_peft_model_state_dict(m,get_peft_model_state_dict(m,adapter_name='sft'),adapter_name='rl')
    batch={'input_ids':torch.randint(0,30,(4,8)),'attention_mask':torch.ones(4,8,dtype=torch.long),
           'response_mask':torch.ones(4,3,dtype=torch.bool),'prompt_length':5}
    m.set_adapter('sft');m.eval()
    with torch.no_grad():reference=response_logits(m,batch).log_softmax(-1)
    m.set_adapter('rl');logits=response_logits(m,batch)
    selected,logp=response_logprobs(logits,batch)
    assert logits.shape==(4,3,31)
    full=m(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],use_cache=False).logits[:,4:-1]
    torch.testing.assert_close(logits,full)
    before={n:p.detach().clone() for n,p in m.named_parameters() if '.sft.' in n}
    optimizer=torch.optim.SGD([p for p in m.parameters() if p.requires_grad],lr=.1)
    rewards=torch.tensor([1.,0.,1.,0.]);adv=rewards-(rewards.sum()-rewards)/3
    assert abs(adv.sum())<1e-6
    loss=-(selected.sum(1)*adv).mean()+.05*(logp.exp()*(logp-reference)).sum(-1).mean()
    optimizer.zero_grad();loss.backward();optimizer.step()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in m.named_parameters() if '.rl.' in n)
    assert all(p.grad is None and torch.equal(p,before[n]) for n,p in m.named_parameters() if '.sft.' in n)


def test_endpoint_never_adds_quotes():
    class FakeService:
        metadata={'evaluation':{}}
        def generate(self,*args):return {'generated_text':'unformatted','format_valid':False}
    app=FastAPI();app.include_router(router);app.state.llm=FakeService()
    with TestClient(app) as c:
        r=c.post('/generate_with_llm',json={'context':'Paris is in France.','question':'Where is Paris?'})
        assert r.status_code==200 and r.json()['generated_text']=='unformatted'
        assert r.json()['format_valid'] is False
        assert c.post('/generate_with_llm',json={'context':'x','question':'q','seed':True}).status_code==422
        app.state.llm=None
        assert c.post('/generate_with_llm',json={'context':'x','question':'q'}).status_code==503


def test_exact_theory_enumeration():
    spec=importlib.util.spec_from_file_location('check_values',Path(__file__).parents[1]/'theory/check_values.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    r=m.verify()
    assert r['terminal_count']==27 and r['rewarding_terminal_count']==1
    assert r['Q_updated_decimal']==1.5
