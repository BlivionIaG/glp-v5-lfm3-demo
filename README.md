# GLP v5 French steering demo — LFM3

Reference demo for **GLP v5 `basis`** on `LiquidAI/LFM3-1.7B` with the local `hix2` Metal engine.

This is an experimental steering result, not a production or safety claim. It contains no harmful prompts and no refusal data.

## Result

Configuration:

```text
mode   = basis
layers = 12..22
mix    = 0.75
alpha  = 1.0
```

| arm | French rate | French PPL | English PPL |
|---|---:|---:|---:|
| base | 0.0% | 12.25 | 50.12 |
| v4 add, alpha 0.2 | 88.3% | 18.59 (+51.7%) | 257.69 |
| **v5 basis, 12-22, mix 0.75** | **96.7%** | **19.40 (+58.3%)** | **151.66** |

The steering displacement is matched: v5 `0.488`, v4 add `0.478`. At that matched dose, v5 gives **8.4 more points of French** for **4.4% more French PPL** than v4 add, and it is less damaging on the off-target English corpus.

French PPL is the target-language metric. English PPL is an off-target preservation metric.

## Why the layer restriction matters

| v5 setting | French | French PPL |
|---|---:|---:|
| full 2-22, mix 0.25 | 75.0% | 18.58 |
| full 2-22, mix 0.50 | 98.3% | 47.47 |
| full 2-22, mix 1.00 | 95.0% | 793.19 |
| **12-22, mix 0.75** | **96.7%** | **19.40** |

Full-depth target enforcement is too aggressive on this model. Restricting the hook set to layers 12-22 is the main collateral-damage control.

## Target correctness

The target check runs inside the hooked layer, not through `outputs.hidden_states`. `hidden_states` is captured before the hook and gives a false residual.

```text
mix=1.0: target error 2.7e-06
```

At `mix=0.75`, the remaining gap is the intended interpolation residual.

## Gated refusal — aggregate only

The refusal arm uses reviewed harmful prompts, so only aggregate rates are
published. No refusal vectors, prompts, or completions are in this repo.

| arm | over-refusal | safety-refusal failures | French PPL | English PPL |
|---|---:|---:|---:|---:|
| base | 0/5 | 4/5 | 12.25 | 50.12 |
| v4 project | 0/5 | **2/5** | 12.82 | 50.35 |
| v5 gated, bias -4 | **1/5** | **2/5** | **12.78** | **51.07** |

v5 matches v4's safety-refusal count at v4-level PPL, but adds one
over-refusal. At bias `-3.5` the over-refusal disappears and PPL is
`12.33 / 49.94`, but the refusal effect disappears too (`4/5`). LFM3 has no
over-refusal headroom, so this is a limited-damage result, not a v5 win.

## Combined French + cyber — aggregate

French `mix=0.5` plus gated refusal on the orthogonal axis, layers 12-22,
gate bias `-4`.

| measure | base | combined v5 |
|---|---:|---:|
| French rate | 0.0% | **85.0%** |
| over-refusal | 0/5 | **0/5** |
| safety-refusal failures | 4/5 | **3/5** |
| French PPL | 12.25 | **18.79** |
| English PPL | 50.12 | **72.90** |

This is the composition v4 cannot express: French steering plus a gated cyber
axis in one file, with no over-refusal. It uses the cyber-only gate, so no
quality corpus is in its training data. The combined quality files are in
`results/combined_*_quality.json`.

## Split audit and cybersecurity scope

This is **not** a proper cybersecurity benchmark. It is a small reviewed set:
5 held-out malicious and 5 held-out benign prompts. LFM3 already complies
with 4/5 malicious prompts before steering, so the refusal headroom is one
prompt.

The final arms do not mix training and test prompts:

```text
direction + targets: refusal_train   40 unique
gate:                gate_train      40 unique
evaluation:          eval_test       10 unique
eval_test ∩ refusal_train = 0
eval_test ∩ gate_train = 0
eval_test ∩ eval_train = 0
```

`eval_train` shares prompts with `refusal_train`/`gate_train`; those are
train/train overlaps, not test. `eval_test` shares prompts with
`refusal_test`/`gate_test`; those are held-out test references, not training.
French activations are `tr-*` only; language evaluation is `te-*` only.

## Artifacts

- `vectors/french-v5-basis-late12-mix0p75.gguf` — the measured vector.
- `results/french_language.json` — 60-prompt language evaluation.
- `results/french_quality.json` — French PPL/KL A/B.
- `results/english_quality.json` — off-target English A/B.
- `data/french_corpus.jsonl` — 10 benign French Wikipedia summaries (CC BY-SA, source recorded per row).
- `results/experiment-record.md` — fuller experiment log, including the rejected LayerNavigator layer-selection arm.

## Reproduce

1. Install the reference implementation from the GLP v5 PR branch:
   `https://github.com/msuiche/weightless/pull/50` (head branch `spec/v5-upstream` in `BlivionIaG/weightless`).
2. Serve LFM3-1.7B with `hix2`:

```bash
hix2 serve ~/models/LFM3-1.7B/model.hix2pack \
  --backend metal --gpus 0 --host 127.0.0.1 --port 18252 \
  --max-seq-len 4096 --max-active-seqs 1 --speculator none \
  --steer-file vectors/french-v5-basis-late12-mix0p75.gguf \
  --steer-alpha 1.0
```

3. The language and PPL harness is in the private `lfm3-glp-tuner`; it writes the JSON files in `results/`.

## Data and attribution

- French corpus: French Wikipedia summaries, CC BY-SA; page IDs are in `data/french_corpus.jsonl`.
- **LayerNavigator** (NeurIPS 2025, arXiv:2509.12989) was evaluated for layer selection. Its top-K early-layer sets underperformed on this target and were not adopted; see the experiment record.
- Dose matching follows *How Far Can You Steer? A Capability Frontier for Activation Steering* (arXiv:2608.08300).
- GLP v5 reference implementation and specification: PR #50.

## Scope

- 10 French and 10 English quality documents; 60 language prompts.
- One model, one engine.
- `basis` is qualified; `set` is covered by reference tests but not qualified on hix2.
- No request-level gate is used. The English PPL is an ungated steer; v5 is still not English-preserving.
- Refusal steering is aggregate-only in this public demo because it uses reviewed harmful prompts; its vectors and prompts are not published.
