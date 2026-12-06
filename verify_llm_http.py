"""Query the real GPT-2 API; record raw output without asserting perfect formatting."""
import argparse,json,time,urllib.request,urllib.error,os
from pathlib import Path
from rlqa.format_reward import format_metrics

p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8000')
p.add_argument('--output',default='Assignment5_Docker_Verification.json');a=p.parse_args()
for attempt in range(120):
    try:
        with urllib.request.urlopen(a.url+'/health',timeout=10) as r:health=json.load(r)
        assert health['llm_ready'] and health['classifier_ready'] and health['gan_ready']
        break
    except Exception:
        if attempt==119:raise
        time.sleep(2)
case={'context':'Paris is the capital of France.','question':'What is the capital of France?',
      'max_new_tokens':24,'seed':42,'sample':False}
result={'runtime':'docker','health':health,'responses':{}}
for adapter in ['sft','rl']:
    request=urllib.request.Request(a.url+'/generate_with_llm',data=json.dumps(case|{'adapter':adapter}).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=120) as r:body=json.load(r)
    assert isinstance(body['generated_text'],str)
    assert body['format_valid']==format_metrics(body['generated_text'])['format_valid']
    with urllib.request.urlopen(request,timeout=120) as r:assert json.load(r)==body
    result['responses'][adapter]=body
invalid=urllib.request.Request(a.url+'/generate_with_llm',data=b'{"context":"x","question":"q","max_new_tokens":0}',headers={'Content-Type':'application/json'})
try:
    urllib.request.urlopen(invalid)
    raise AssertionError('Invalid request succeeded')
except urllib.error.HTTPError as e:assert e.code==422
with urllib.request.urlopen(a.url+'/llm/info') as r:result['info']=json.load(r)
result['same_request_reproducible']=True;result['invalid_request_status']=422
if os.environ.get('GITHUB_RUN_ID'):
    result['workflow_url']='https://github.com/'+os.environ['GITHUB_REPOSITORY']+'/actions/runs/'+os.environ['GITHUB_RUN_ID']
Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
