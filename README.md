# Assignment 5: RL Post-Training for GPT-2 QA

Reconstructs the Module 9 question-answering model from `openai-community/gpt2`
and `rajpurkar/squad`, then post-trains it with the Module 11 REINFORCE principle.
The selected format is a nonempty answer enclosed in exactly one pair of double
quotation marks. The API returns raw model text; it never adds or repairs quotes.

Work is isolated on `assignment5-rl-format`. No PR or merge is required, and
previous assignment branches stay unchanged. Actual training and evaluation records are included under `reports/llm`.

## Reproduce

Python 3.12, CPU:

```sh
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-training.txt
python prepare_llm.py --base-dir models/gpt2_base
python train_llm.py sft --base-dir models/gpt2_base --run-dir runs/assignment5 --steps 256
python retry_rl.py
python finalize_llm.py --run-dir runs/assignment5-retry
```

The full public GPT-2 model is pinned to revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`, and every base file is SHA-256 checked.
The 548 MB public base weights are downloaded during Docker build, not committed
as an oversized Git file. The SFT and RL LoRA adapters are shipped with the project.
No inference API, reward LLM or paid compute service is used.

The CPU reference SFT subset contains 1024 SQuAD training examples. A disjoint
128-example training subset supplies RL prompts. Evaluation uses 32 eligible
examples from the official validation split. The original pool-selection prompts
fit 128 GPT-2 tokens; demonstrated inference/RL prompts fit 176 tokens and answers at most 21 tokens. Examples are shuffled
with fixed seeds; no gold-answer-centered context cropping is used. This is a
short-context subset evaluation, not a full SQuAD benchmark.

## RL algorithm

Each action is a generated GPT-2 token; state is the prompt and response prefix.
An episode ends at EOS or the 24-token response limit. The terminal reward gives
partial credit for an opening or closing double quote, extra credit for the
complete format, a small quote-exploration bonus, and token-F1 content credit.
Empty and repetitive outputs are penalized. This is hand-designed reward shaping,
not proof of factual correctness. The exact function is in `rlqa/format_reward.py`.

Four independent rollouts share a prompt. Each sequence gets a leave-one-out
reward baseline, and sampled-action log-probabilities are weighted by the detached
advantage. Loss uses a fixed-horizon constant scaling, a categorical KL penalty
to the frozen SFT adapter and a small entropy bonus. Sampling is temperature 1
with the full vocabulary: no top-k/p filtering, forced quote tokens or format
logits constraints. Dropout is disabled for RL sampling and gradient scoring so
both use the same policy distribution. All response-action log-probabilities, including EOS,
contribute to the loss; prompt-token and post-EOS-padding log-probabilities are
masked out. The prompt context still influences gradients through the response.

The SFT reference adapter is never optimized during RL. Only the cloned RL LoRA
adapter receives updates. Shared frozen GPT-2 weights save memory. Inference
adapter selection is locked to prevent concurrent requests from switching each
other's adapters.

## Deployment

```sh
docker build -t assignment5-fastapi .
docker run --rm -p 8000:80 assignment5-fastapi
```

Open http://127.0.0.1:8000/docs. POST `/generate_with_llm` accepts context,
question, adapter (`sft` or `rl`), max_new_tokens, seed and sample. GET `/llm/info`
reports readiness, format and recorded evaluation results. Existing text, image,
GAN, EBM and diffusion routes are retained. Runtime loading is local-only/offline.

The response includes `generated_text` exactly as decoded and a separately checked
`format_valid` flag. `answer` extracts the inner text only when the format is
already valid; it does not alter `generated_text`. Long prompts are rejected
rather than silently cropped. Missing adapters return 503 and invalid requests 422.

## Interpretation

Report formatting success and answer token F1 separately on identical held-out
prompts/decoding settings before and after RL. Formatting can improve while QA
quality worsens, including reward hacking or repetitive answers. No guaranteed
format compliance, factual accuracy, general chat quality or full SQuAD score is
claimed. The final adapters come from a fixed training budget, not validation-set
selection. Training metrics are not substitutes for held-out evaluation.

`theory/Assignment5_Theory.md` contains all subparts of the two theory questions.
`theory/check_values.py` exhaustively checks all 27 outcomes using exact fractions.
Notebook, HTML, checkpoints and measured verification will accompany the final
submission. Prepared with OpenAI Codex assistance.

References: course Module 9 LLM class activity and Module 11 RL notebook;
https://mmerler.github.io/applied_genai_notebooks/Module%209/llm_code/ ;
https://mmerler.github.io/applied_genai_notebooks/Module%2011/practical_rl_llm/ ;
https://huggingface.co/openai-community/gpt2 ;
https://huggingface.co/datasets/rajpurkar/squad .

## Documented second attempt

The initial 200-update run improved answer token F1 on its 32-example development
subset but achieved 0/32 strict-format successes before and after RL. It is not
counted as solving the formatting objective. Its full metrics and examples are
archived under `reports/llm/attempt1/`, with source commit and workflow provenance.

The next attempt adds one unrelated, context-based quoted-answer demonstration
to the prompt and strengthens format/content rewards. This is natural prompt
conditioning, not forced decoding or output wrapping. The SFT baseline and RL
policy receive the **identical** demonstrated prompt. A fresh 32-example official
validation subset excludes every initial-attempt evaluation ID. Only the RL
adapter is retrained; the SQuAD SFT baseline is preserved unchanged.

## Actual final results

Identical fresh 32-example validation subset and demonstrated prompts, greedy decoding:

| Metric | SFT | RL |
|---|---:|---:|
| Strict format | 1/32 (3.13%) | 27/32 (84.38%) |
| Answer token F1 | 48.27% | 37.14% |

Formatting improves by 81.25 percentage points, while answer F1 decreases.
This is a measured format/content tradeoff, not improved overall QA quality.
All 72 LoRA parameter tensors changed; the frozen SFT adapter is retained.
Training provenance: https://github.com/fuyuansun1118-byte/assignment1-fastapi/actions/runs/47602220337

To reproduce the final RL stage from the shipped SFT adapter and frozen data, run
`python retry_rl.py` then `python finalize_llm.py --run-dir runs/assignment5-retry`.
The first SFT reconstruction command above is optional for rebuilding SFT.

## Verified deliverables

`Assignment5.ipynb` has 14 executed code cells and no error outputs;
`Assignment5.html` embeds the results and training plot. Full regression testing
passed 37 tests. A real Docker build/start and HTTP checks passed, including
both adapters, repeatability, readiness and invalid-input handling. The Paris
example returned raw ` Paris` before RL and raw ` "Paris"` after RL.
Evidence: `Assignment5_Test_Results.txt` and `Assignment5_Docker_Verification.json`.
Verification run: https://github.com/fuyuansun1118-byte/assignment1-fastapi/actions/runs/47603350195

Submit the notebook and HTML together with the branch URL. The complete ZIP
also contains the deployable source, adapter weights and theory derivations.
