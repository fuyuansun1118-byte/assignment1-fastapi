"""Locked adapter selection and raw decoding; this service never wraps the answer."""
import json,threading
from pathlib import Path
from .policy import load_tokenizer,load_two_adapters,make_prompt,rollout,MAX_PROMPT
from .format_reward import format_metrics,FORMAT_DESCRIPTION
from .assets import sha256_file

class LLMService:
    def __init__(self,base_dir,sft_dir,rl_dir,metadata_path):
        self.metadata=json.loads(Path(metadata_path).read_text())
        for name,path in [('sft',Path(sft_dir)),('rl',Path(rl_dir))]:
            expected=self.metadata['adapter_sha256'][name]
            if sha256_file(path/'adapter_model.safetensors')!=expected:
                raise ValueError(f'{name} adapter checksum mismatch')
        self.tokenizer=load_tokenizer(base_dir)
        self.model=load_two_adapters(base_dir,sft_dir,rl_dir)
        self.model.eval()
        self.lock=threading.Lock()

    def generate(self,context,question,adapter='rl',max_new_tokens=24,seed=42,sample=False):
        prompt=make_prompt(context,question,True)
        if len(self.tokenizer.encode(prompt,add_special_tokens=False))>MAX_PROMPT:
            raise ValueError(f'The complete prompt must be at most {MAX_PROMPT} GPT-2 tokens; use a shorter context/question.')
        with self.lock:
            self.model.set_adapter(adapter);self.model.eval()
            result=rollout(self.model,self.tokenizer,[prompt],seed,max_new_tokens,sample)
        text=result['texts'][0]
        metrics=format_metrics(text)
        return {'generated_text':text,'format_valid':metrics['format_valid'],
                'answer':metrics['body'] if metrics['format_valid'] else None,
                'adapter':adapter,'format_description':FORMAT_DESCRIPTION}
