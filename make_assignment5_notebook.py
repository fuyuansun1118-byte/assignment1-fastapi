"""Execute a self-contained report notebook against the real delivered GPT-2 adapters."""
from pathlib import Path
import ast,json
import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter

p=Path('.');cells=[]
def md(s):cells.append(nbf.v4.new_markdown_cell(s))
def code(s):cells.append(nbf.v4.new_code_cell(s))
def inline_module(name):
    source=(p/name).read_text()
    tree=ast.parse(source)
    tree.body=[n for n in tree.body if not (isinstance(n,ast.ImportFrom) and n.level>0)]
    return ast.unparse(tree)

metadata=json.loads((p/'models/llm_metadata.json').read_text())
base_manifest=json.loads((p/'models/llm_base_manifest.json').read_text())
sft_config=json.loads((p/'reports/llm/sft_config.json').read_text())
rl_config=json.loads((p/'reports/llm/rl_config.json').read_text())
before=json.loads((p/'reports/llm/evaluation_before.json').read_text())
after=json.loads((p/'reports/llm/evaluation_after.json').read_text())
assert [x['id'] for x in before['examples']]==[x['id'] for x in after['examples']]
md('''# Assignment 5 — Reinforcement Learning Post-Training for GPT-2 QA
**Fuyuan Sun | Applied Generative AI**

The Module 9 checkpoint was unavailable, so its workflow was reconstructed:
pretrained **openai-community/gpt2** was fine-tuned on **SQuAD** with LoRA, then
a separate cloned adapter was post-trained using the Module 11 policy-gradient
principle (REINFORCE). This is a CPU reference reconstruction, not a claim to
possess the original in-class checkpoint.

**Required format:** one nonempty answer enclosed in exactly one pair of double
quotation marks, ignoring outer whitespace. The raw model output is checked;
the API never adds or repairs quotes. A reported failure remains a failure.

**Independent Assignment 5 branch:**
[assignment5-rl-format](https://github.com/fuyuansun1118-byte/assignment1-fastapi/tree/assignment5-rl-format).
The other assignment branches are unchanged; no PR or merge is required.

## Running this notebook
Use Python 3.12 and the repository's `requirements-notebook.txt`. Run All performs
fresh inference and numerical theory checks, but **does not retrain by default**.
It needs the public GPT-2 base (~548 MB) and the supplied small adapters. They
are verified by SHA-256. When absent locally they are downloaded into
`assignment5_artifacts`; internet access and roughly 2 GB of free RAM are needed.
The HTML export contains the recorded outputs for reading without rerunning.

Training/evaluation records below are explicitly saved results from actual runs,
not results fabricated by the optional training cell. Default fresh examples
use the first three held-out records, not hand-picked successful outputs.''')
code('''from pathlib import Path
import json, math, hashlib, urllib.request
import torch
from IPython.display import display, Markdown

torch.set_num_threads(4)
ARTIFACTS = Path("assignment5_artifacts")
ARTIFACTS.mkdir(exist_ok=True)
print("PyTorch:", torch.__version__)
print("Inference device: CPU")''')
md('''## 1. Reward and format validation

The terminal reward is computed from decoded text and a reference answer. It
provides partial opening/closing quote credit, extra complete-format credit,
small exploration credit, and answer token-F1 credit. Empty and repetitive
responses are penalized. The reward is non-differentiable; policy gradients
flow through sampled-token log-probabilities. F1 is a content proxy, not proof
of factual correctness. Reward hacking remains possible and is discussed below.''')
code(inline_module('rlqa/format_reward.py'))
md('''## 2. GPT-2 policy and shared adapters

The public base model is pinned to revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`. LoRA targets GPT-2 attention and output
projection modules with rank 8 and alpha 16. The shared GPT-2 parameters remain
frozen. The SFT adapter is used as a fixed reference, and only the cloned RL
adapter is optimized during post-training.

Rollouts sample the full vocabulary at temperature 1, with no top-k/p filtering,
forced quote tokens or format constraints. Dropout is disabled for both RL
sampling and scoring. Prompt and post-EOS padding positions are masked; the
sampled EOS decision contributes to the policy gradient.''')
code(inline_module('rlqa/policy.py'))
code(inline_module('rlqa/assets.py'))
md('''## 3. Load checksum-verified base and adapters

The repository's base directory is used when present; otherwise the public base
is downloaded. The small SFT/RL adapters are loaded locally or fetched from the
Assignment 5 branch. No remote inference service is used.''')
code('base_manifest = '+repr(base_manifest)+'\ncheckpoint_metadata = '+repr(metadata)+'''
manifest_path = ARTIFACTS / "llm_base_manifest.json"
manifest_path.write_text(json.dumps(base_manifest))
metadata_path = ARTIFACTS / "llm_metadata.json"
metadata_path.write_text(json.dumps(checkpoint_metadata))
BASE_DIR = Path("models/gpt2_base")
if not BASE_DIR.exists(): BASE_DIR = ARTIFACTS / "gpt2_base"
ensure_base(BASE_DIR, manifest_path)
adapter_dirs = {}
for name in ["sft", "rl"]:
    folder = Path(f"models/llm_{name}")
    if not folder.exists():
        folder = ARTIFACTS / f"llm_{name}"
        folder.mkdir(parents=True, exist_ok=True)
        for filename in ["adapter_config.json", "adapter_model.safetensors"]:
            target = folder / filename
            if not target.exists():
                urllib.request.urlretrieve(
                    "https://raw.githubusercontent.com/fuyuansun1118-byte/assignment1-fastapi/"
                    f"assignment5-rl-format/models/llm_{name}/{filename}", target)
    assert sha256_file(folder/"adapter_model.safetensors") == checkpoint_metadata["adapter_sha256"][name]
    adapter_dirs[name] = folder
print("Pinned GPT-2 base and both adapter checksums verified")''')
md('''## 4. Data and actual training implementation

The SFT reconstruction uses 1024 eligible SQuAD training records; the RL pool is
a disjoint 128 records from the same training split. Evaluation uses 32 eligible
records from the official validation split, with the same prompt, greedy decoder
and response budget before and after RL. Complete format-instructed prompts must
fit 176 tokens under the final demonstrated prompt, and reference answers at most
21 tokens. The original SFT/RL training pool was selected using a 128-token
instruction prompt and retained unchanged. There is **no gold-answer-position
context cropping**. This is a short-context subset, not a full SQuAD benchmark.

The first 200-update prompt/reward attempt achieved 0/32 strict-format successes
before and after RL, despite improving answer F1. It is archived as an unsuccessful
format attempt under `reports/llm/attempt1/`. A one-example format demonstration
and revised rewards were then used. The main before/after table below uses a
**fresh** 32-example official validation subset, excluding every first-attempt
evaluation ID. Both models receive the same final demonstrated prompt, so its
benefit alone is not attributed to RL.

SFT learns unformatted answer completions, with prompt/padding labels masked out.
For RL, four rollouts share a prompt, each receiving a leave-one-out baseline.
The REINFORCE term weights all sampled response log-probabilities by detached
advantages. A fixed 24-token horizon constant scales the loss. Categorical KL to
the SFT reference and a small entropy bonus regularize optimization.

The code below is the actual project implementation, with only package-relative
imports removed so these definitions can execute independently in this notebook.''')
code(inline_module('rlqa/data.py'))
code(inline_module('rlqa/training.py'))
code('recorded_sft_config = '+repr(sft_config)+'\nrecorded_rl_config = '+repr(rl_config)+'''
print("Recorded SFT configuration:")
print(json.dumps(recorded_sft_config, indent=2))
print("Recorded RL configuration:")
print(json.dumps(recorded_rl_config, indent=2))
RUN_TRAINING = False
if RUN_TRAINING:
    run_dir = ARTIFACTS / "fresh_training_run"
    train_sft(BASE_DIR, run_dir, steps=recorded_sft_config["sft_steps"])
    train_rl(BASE_DIR, run_dir, steps=recorded_rl_config["steps"],
             group_size=recorded_rl_config["group_size"], seed=recorded_rl_config["seed"],
             lr=recorded_rl_config["learning_rate"], kl_beta=recorded_rl_config["kl_beta"])
else:
    print("Retraining skipped. Fresh inference below uses the delivered reference adapters.")''')
md('''## 5. Recorded training curves and held-out comparison

These logs come from the completed SFT/RL runs. The following plotting cell
renders actual logged values. On-policy training format fractions use only four
sampled rollouts per update and are noisy; they are not held-out success rates.
Held-out formatting and answer F1 are reported separately. No best checkpoint is
selected using the validation examples.''')
sft_history=json.loads((p/'reports/llm/sft_history.json').read_text())
rl_history=json.loads((p/'reports/llm/rl_history.json').read_text())
code('recorded_sft_history = '+repr(sft_history)+'\nrecorded_rl_history = '+repr(rl_history)+'''
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
fig, axes = plt.subplots(3,1,figsize=(10,8))
curves = [([r["answer_token_cross_entropy"] for r in recorded_sft_history], "SFT answer-token cross-entropy", "#2364aa"),
          ([r["mean_reward"] for r in recorded_rl_history], "RL mean terminal reward (4 rollouts)", "#d97706"),
          ([r["format_rate"] for r in recorded_rl_history], "RL on-policy strict-format fraction", "#16836d")]
for ax, (values, label, color) in zip(axes,curves):
    xs = np.arange(1,len(values)+1)
    ax.plot(xs,values,color=color,alpha=.25,label="Raw")
    width = min(10,len(values))
    ax.plot(xs[width-1:],np.convolve(values,np.ones(width)/width,mode="valid"),color=color,label=f"{width}-update mean")
    ax.set_ylabel(label); ax.set_xlabel("Optimizer update"); ax.grid(alpha=.2); ax.legend()
axes[2].set_ylim(-.05,1.05)
fig.tight_layout()
plt.show()''')
code('recorded_before = '+repr(before)+'\nrecorded_after = '+repr(after)+'''
rows = ["| Metric | SFT baseline | After RL |", "|---|---:|---:|"]
b = recorded_before["summary"]; a = recorded_after["summary"]
assert [r["id"] for r in recorded_before["examples"]] == [r["id"] for r in recorded_after["examples"]]
rows += [f"| Held-out examples | {b['examples']} | {a['examples']} |",
         f"| Strict-format count | {b['format_valid_count']} | {a['format_valid_count']} |",
         f"| Strict-format rate | {100*b['format_rate']:.2f}% | {100*a['format_rate']:.2f}% |",
         f"| Answer token F1 | {100*b['answer_token_f1']:.2f}% | {100*a['answer_token_f1']:.2f}% |"]
display(Markdown("\\n".join(rows)))
print("Decoding:",a["decoding"])
print("Format-rate change:",100*(a["format_rate"]-b["format_rate"]),"percentage points")''')
md('''**Interpretation and limits:** the table reports the observed subset result,
not a guaranteed behavior on new inputs. A higher formatting rate does not imply
better QA or factual accuracy. Token F1 is an extractive lexical measure;
repetitive or generic quoted answers can satisfy format while answering poorly.
Inspect the raw before/after examples and both metrics rather than inferring
quality from reward alone. This small LoRA/CPU reference is not a production
assistant, and no comparison with modern instruction-tuned LLMs is claimed.''')
md('''## 6. Fresh raw inference, with no output wrapper

This code loads the real adapters and generates responses for the first three
held-out examples. `generated_text` is exactly the tokenizer's decoded output.
Both a raw line and Python repr are printed to expose whitespace and delimiters.
Only the validity check trims outer whitespace. The optional `answer` field
extracts content from an already valid result; it cannot repair an invalid one.''')
code(inline_module('rlqa/service.py'))
code('''service = LLMService(BASE_DIR,adapter_dirs["sft"],adapter_dirs["rl"],metadata_path)
for record in recorded_after["examples"][:3]:
    print("\\nQuestion:",record["question"])
    print("Reference:",record["references"])
    for adapter in ["sft","rl"]:
        answer = service.generate(record["context"],record["question"],adapter=adapter)
        print(adapter, "raw string:",answer["generated_text"])
        print("repr:",repr(answer["generated_text"]),"format_valid:",answer["format_valid"])
''')
md('''## 7. FastAPI and Docker

The independent Assignment 5 branch preserves prior endpoints and adds
`POST /generate_with_llm` and `GET /llm/info`. The request supplies context,
question and `adapter` (`sft` or `rl`). No API code adds a prefix, suffix or quote.
Model loading is local-only at runtime; the pinned public base is downloaded and
checksum-verified during Docker build.

```sh
git clone --branch assignment5-rl-format https://github.com/fuyuansun1118-byte/assignment1-fastapi.git
cd assignment1-fastapi
docker build -t assignment5-fastapi .
docker run --rm -p 8000:80 assignment5-fastapi
curl -X POST http://127.0.0.1:8000/generate_with_llm \\
 -H 'Content-Type: application/json' \\
 -d '{"context":"Paris is the capital of France.","question":"What is the capital of France?","adapter":"rl"}'
```

### API module
```python
'''+(p/'app/llm_api.py').read_text()+'''\n```

### Recorded Docker evidence
The next cell displays actual saved HTTP checks, not a container launched by
this notebook. Readiness, raw outputs, independent format checks, repeated
requests and invalid-request handling are verified. An HTTP success alone does
not establish correct answers or perfect format compliance.''')
evidence=json.loads((p/'Assignment5_Docker_Verification.json').read_text())
code('recorded_docker_evidence = '+repr(evidence)+'\nprint(json.dumps(recorded_docker_evidence,indent=2))')
md('## 8. Theory — all subparts\n\n'+(p/'theory/Assignment5_Theory.md').read_text().split('\n',1)[1])
md('### Executed exact enumeration and Q update\nThese are exact fractions, not Monte Carlo estimates.')
s=(p/'theory/check_values.py').read_text();s=s[:s.index("if __name__")]
code(s+'\nprint(json.dumps(verify(),indent=2))')
md('''## References and submission

- [Assignment 5 separate branch](https://github.com/fuyuansun1118-byte/assignment1-fastapi/tree/assignment5-rl-format)
- [Module 9 LLM class activity](https://mmerler.github.io/applied_genai_notebooks/Module%209/llm_code/)
- [Module 11 RL notebook](https://mmerler.github.io/applied_genai_notebooks/Module%2011/practical_rl_llm/)
- [GPT-2 model card](https://huggingface.co/openai-community/gpt2)
- [SQuAD dataset](https://huggingface.co/datasets/rajpurkar/squad), Rajpurkar et al.; dataset card license CC BY-SA 4.0.
- [PEFT documentation](https://huggingface.co/docs/peft/package_reference/peft_model)

Include the Assignment 5 branch URL with the notebook and HTML so the instructor
can obtain the deployable application and actual adapters. Previous branches
remain unchanged. Prepared with OpenAI Codex assistance.''')
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python','version':'3.12'}})
client=NotebookClient(nb,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(p.resolve())}})
client.execute();nbf.validate(nb)
for cell in nb.cells:
    if cell.cell_type=='code':
        assert cell.execution_count is not None
        assert not any(o.output_type=='error' for o in cell.outputs)
nbf.write(nb,'Assignment5.ipynb')
export=HTMLExporter(template_name='lab');export.embed_images=True
html,_=export.from_notebook_node(nb,resources={'metadata':{'name':'Assignment5'}})
Path('Assignment5.html').write_text(html)
print('Executed notebook and HTML generated:',len(cells),'cells')
