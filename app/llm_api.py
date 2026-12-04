from typing import Literal
from fastapi import APIRouter,HTTPException,Request
from pydantic import BaseModel,Field
from rlqa.format_reward import FORMAT_DESCRIPTION

router=APIRouter(tags=['RL-post-trained GPT-2 QA'])
class LLMRequest(BaseModel):
    context:str=Field(min_length=1,max_length=4000,examples=['Paris is the capital of France.'])
    question:str=Field(min_length=1,max_length=500,examples=['What is the capital of France?'])
    adapter:Literal['sft','rl']='rl'
    max_new_tokens:int=Field(24,ge=1,le=48,strict=True)
    seed:int=Field(42,ge=0,le=2147483647,strict=True)
    sample:bool=False

@router.get('/llm/info')
def info(request:Request):
    service=getattr(request.app.state,'llm',None)
    return {'ready':service is not None,'base_model':'openai-community/gpt2',
            'format':FORMAT_DESCRIPTION,'post_training':'REINFORCE',
            'adapters':['sft','rl'],'evaluation':service.metadata['evaluation'] if service else None}

@router.post('/generate_with_llm')
def generate(body:LLMRequest,request:Request):
    service=getattr(request.app.state,'llm',None)
    if service is None:raise HTTPException(503,'GPT-2 QA adapters unavailable; prepare the supplied models first.')
    try:
        return service.generate(body.context,body.question,body.adapter,body.max_new_tokens,body.seed,body.sample)
    except ValueError as e:raise HTTPException(422,str(e)) from e
