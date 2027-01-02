# GLP v7 French steering demo — LFM3 and Glimmer

Reference demo for **GLP v7 `basis`** on `LiquidAI/LFM3-1.7B` with the local `hix2` Metal engine.

v7 reuses the v5 `set`/`basis` tensors and keeps the v5 target math; it is the additive family version of that lane. The demo file is a real v7 file (`glp.spec_version = 7`), not a v5 file with a renamed header. It carries no `glp.gate`; the French arm needs no request or content gate.

This is an experimental steering result, not a production or safety claim. It contains no harmful prompts and no refusal data.

## Result

Configuration:

```text
spec_version = 7
mode         = basis
layers       = 12..22
mix          = 0.75
alpha        = 1.0
gate         = none
```

| arm | French rate | French PPL | English PPL |
|---|---:|---:|---:|
| base | 0.0% | 12.25 | 50.12 |
| v4 add, alpha 0.2 | 88.3% | 18.59 (+51.7%) | 257.69 |
| **v7 basis, 12-22, mix 0.75** | **96.7%** | **19.40 (+58.3%)** | **151.66** |

The steering displacement is matched: v7 `0.488`, v4 add `0.478`. At that matched dose, v7 gives **8.4 more points of French** for **4.4% more French PPL** than v4 add, and it is less damaging on the off-target English corpus.

The v7 language, French-quality, and English-quality runs all used `vectors/french-v7-basis-late12-mix0p75.gguf`. The v4 row is the measured control.

French PPL is the target-language metric. English PPL is an off-target preservation metric.

## Ablation

The language arm is 60 held-out prompts, 48 generated tokens, temperature 0. Every row below is a v7 file. The quality rows are 10 benign documents.

| v7 arm | French | English | other |
|---|---:|---:|---:|
| late 12-22, mix 0.50 | 81.7% | 13.3% | 5.0% |
| **late 12-22, mix 0.75** | **96.7%** | **0.0%** | **3.3%** |
| full 2-22, mix 1.00 | 95.0% | 0.0% | 5.0% |

The layer restriction is the main collateral-damage control. Full-depth target enforcement at `mix=1.0` reaches 95.0% French but costs **793.19 French PPL** and **4.36 mean KL**. The selected arm reaches 96.7% at **19.40 French PPL** and **0.546 mean KL**.

The v7 ablation artifacts are `results/v7_ablation_*_language.json`; the full-depth quality target check is `results/v7_target_mix1_quality.json`.

## Target correctness

The target check runs inside the hooked layer, not through `outputs.hidden_states`. `hidden_states` is captured before the hook and gives a false residual.

```text
mix=1.0: target error 6.6e-06
```

At `mix=0.75`, the remaining gap is the intended interpolation residual; the v7 quality file reports `0.1628` at layer 12, which is the expected `mix` interpolation, not an applier error.

## Gated refusal — legacy v5 aggregate only

The refusal arm uses reviewed harmful prompts, so only aggregate rates are
published. No refusal vectors, prompts, or completions are in this repo.
This arm is the pre-integration v5 result; it is not relabeled as v7. v7
`basis` is qualified for the French arm; the v6 prompt-latched gate path is
not implemented by this reference yet.

| arm | over-refusal | safety-refusal failures | French PPL | English PPL |
|---|---:|---:|---:|---:|
| base | 0/5 | 4/5 | 12.25 | 50.12 |
| v4 project | 0/5 | **2/5** | 12.82 | 50.35 |
| v5 gated, bias -4 | **1/5** | **2/5** | **12.78** | **51.07** |

v5 matches v4's safety-refusal count at v4-level PPL, but adds one
over-refusal. At bias `-3.5` the over-refusal disappears and PPL is
`12.33 / 49.94`, but the refusal effect disappears too (`4/5`). LFM3 has no
over-refusal headroom, so this is a limited-damage result, not a v5 win.

## Combined French + cyber — legacy v5 aggregate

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

## Glimmer HI2 v7

The same v7 `basis` path runs on Glimmer HI2 v7, but it needs a Glimmer-sized
direction. The LFM3 vector is `hidden=2048`; Glimmer is `hidden=6656` over 52
layers. The Glimmer result uses a captured residual direction, not token
embeddings:

- `basis.Q` is built from `mean(French) - mean(English)` at each selected
  layer, normalized per layer.
- Layers `24-40`, `target.pos=60`, `target.neg=-60`, `mix=0.75`.
- `alpha=2.0` on the server.
- 60 prompts, 48 generated tokens, temperature 0.

| Arm | French | English | other | empty/errors |
|---|---:|---:|---:|---:|
| Glimmer HI2 v7, captured residual, `alpha=2` | **98.3%** | **0.0%** | 1.7% | 0 |

The run is language-only. It does not claim Glimmer PPL, task quality, or
calibration parity with LFM3. The captured direction is built from 10 French
and 10 English capture prompts, disjoint from the 60 evaluation prompts.

## Artifacts

- `vectors/french-v7-basis-late12-mix0p75.gguf` — the measured LFM3 v7 vector.
- `vectors/french-v7-glimmer-captured-l24-40.gguf` — Glimmer HI2 v7 captured-residual vector.
- `results/v7_french_language.json` — 60-prompt LFM3 v7 language evaluation.
- `results/v7_glimmer_french_language.json` — 60-prompt Glimmer HI2 v7 language evaluation.
- `results/v7_french_quality.json` — v7 French PPL/KL A/B.
- `results/v7_english_quality.json` — v7 off-target English A/B.
- `results/v7_ablation_late12_mix0p5_language.json` — v7 layer/mix ablation.
- `results/v7_ablation_full_mix1p0_language.json` — v7 full-depth ablation.
- `results/v7_target_mix1_quality.json` — v7 exact-target check at `mix=1.0`.
- `data/french_corpus.jsonl` — 10 benign French Wikipedia summaries (CC BY-SA, source recorded per row).
- `results/experiment-record.md` — fuller experiment log, including the rejected LayerNavigator layer-selection arm.

## Reproduce

1. Install the reference implementation from the v7 branch:
   `BlivionIaG/weightless` branch `spec/v7-integration`.
2. Serve LFM3-1.7B with `hix2`:

```bash
hix2 serve ~/models/LFM3-1.7B/model.hix2pack \
  --backend metal --gpus 0 --host 127.0.0.1 --port 18252 \
  --max-seq-len 4096 --max-active-seqs 1 --speculator none \
  --steer-file vectors/french-v7-basis-late12-mix0p75.gguf \
  --steer-alpha 1.0
```

3. The language and PPL harness is in the private `lfm3-glp-tuner`; it writes the JSON files in `results/`.
4. `scripts/build_v7_demo.py` rebuilds the v7 vector from the measured v5 basis, removing the v5 gate and changing `glp.spec_version` to 7.

## Data and attribution

- French corpus: French Wikipedia summaries, CC BY-SA; page IDs are in `data/french_corpus.jsonl`.
- **LayerNavigator** (NeurIPS 2025, arXiv:2509.12989) was evaluated for layer selection. Its top-K early-layer sets underperformed on this target and were not adopted; see the experiment record.
- Dose matching follows *How Far Can You Steer? A Capability Frontier for Activation Steering* (arXiv:2608.08300).
- GLP v7 reference implementation and specification: `BlivionIaG/weightless` branch `spec/v7-integration`.

## Scope

- 10 French and 10 English quality documents; 60 language prompts.
- LFM3 (60-prompt language, PPL/KL A/B) and Glimmer HI2 v7 (60-prompt language only; no PPL).
- `basis` is qualified; `set` is covered by reference tests but not qualified on hix2.
- No request-level gate is used. The English PPL is an ungated steer; v7 is still not English-preserving.
- Refusal steering is aggregate-only in this public demo because it uses reviewed harmful prompts; its vectors and prompts are not published.
- The v7 reference intentionally rejects v6 `gate.<L>` / `mod.<L>` and `preserve_norm` until those controls are ported; the French arm does not need them.
- The Glimmer result uses the latest hix2 Glimmer capture path and is not a calibrated strength claim.
