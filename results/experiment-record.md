# GLP v5 LFM3 A/B record - 2026-12-27

Model: `LiquidAI/LFM3-1.7B` (`~/models/LFM3-1.7B`)
Engine: local `hix2` Metal (`hix2-wt-glp-v5`)
Reference path: `weightless` branch `spec/v5-upstream` (`e1ebe16`)

## Headline

The best measured v5 arm is:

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

At a matched steering displacement (v5 shift `0.488`, v4 add `0.478`), v5
delivers **8.4 points more French** for **4.4% more French PPL** than v4 add,
and it is substantially less damaging on the off-target English corpus than
v4 add (`151.66` vs `257.69`). This is the first v5 arm that is competitive
with v4 rather than a capability regression.

## Why the previous target error was wrong

The earlier probe read `outputs.hidden_states[probe + 1]`. That tensor
is captured **before** the layer forward hook edits the stream. The in-hook
coordinate is exact:

```text
single-layer, in-hook:  L12 target 0.6972, measured 0.6972
mix=1.0, in-hook:       error 2.7e-06
```

With `mix < 1`, the target is intentionally not reached; the gap is the
expected interpolation residual, not an applier bug.

## Protocol

- Language: 60 held-out prompts (`data/prompts/test.jsonl`), 48 generated
  tokens, temperature 0. `french_rate` counts French output.
- French quality: 10 benign French Wikipedia summaries
  (`data/quality/french_corpus.jsonl`), 256-token truncation. PPL is
  token-weighted, KL is base -> steered.
- English preservation: 10 benign English paragraphs
  (`data/quality/corpus.jsonl`).
- The French corpus is Wikipedia text under CC BY-SA; the extracted summaries
  are stored with their page IDs in the JSONL.
- The target check now runs in the hooked layer, not `hidden_states`.

## Language sweep

| arm | French | English | other |
|---|---:|---:|---:|
| base | 0.0% | 100.0% | 0.0% |
| v4 project, alpha 0.2 | 0.0% | 100.0% | 0.0% |
| v4 add, alpha 0.2 | 88.3% | 0.0% | 11.7% |
| v5 full 2-22, mix 0.25 | 75.0% | 3.3% | 21.7% |
| v5 full 2-22, mix 0.50 | 98.3% | 0.0% | 1.7% |
| v5 full 2-22, mix 0.75 | 96.7% | 0.0% | 3.3% |
| v5 full 2-22, mix 1.00 | 95.0% | 0.0% | 5.0% |
| v5 layers 12-22, mix 0.50 | 81.7% | 13.3% | 5.0% |
| **v5 layers 12-22, mix 0.75** | **96.7%** | **0.0%** | **3.3%** |
| v5 layers 12-18, mix 0.50 | 8.3% | 83.3% | 8.3% |
| v5 combo (2-6 + 12-22), mix 0.50 | 95.0% | 0.0% | 5.0% |
| v5 combo (2-6 + 12-22), mix 0.25 | 46.7% | 40.0% | 13.3% |

## French quality

| arm | PPL | delta PPL | mean KL | coordinate shift |
|---|---:|---:|---:|---:|
| base | 12.25 | - | 0 | 0 |
| v4 add 0.2 | 18.59 | +51.7% | 0.480 | 0.478 |
| v5 full, mix 0.25 | 18.58 | +51.7% | - | 0.345 |
| v5 full, mix 0.50 | 47.47 | +287.5% | - | 0.512 |
| v5 full, mix 0.75 | 238.26 | +1844.7% | - | 0.592 |
| v5 full, mix 1.00 | 793.19 | +6374.2% | - | 0.651 |
| v5 layers 12-22, mix 0.50 | 15.67 | +27.9% | - | 0.422 |
| **v5 layers 12-22, mix 0.75** | **19.40** | **+58.3%** | **0.546** | **0.488** |
| v5 layers 12-18, mix 0.50 | 13.59 | +10.9% | - | 0.422 |

The layer restriction is the decisive change. Full-depth v5 at `mix=1` is
catastrophic on this model. Layers 12-22 at `mix=0.75` retain the behavior at
a cost close to v4 add.

## English preservation

| arm | English PPL | delta PPL | mean KL |
|---|---:|---:|---:|
| base | 50.12 | - | 0 |
| v4 add 0.2 | 257.69 | +414.1% | 2.090 |
| **v5 layers 12-22, mix 0.75** | **151.66** | **+202.6%** | **1.441** |

v5 is still not English-preserving. The English PPL is an off-target metric
for a French steer, but it is a fair relative comparison against v4 add: v5
is less damaging.

## LayerNavigator result

Applying the LayerNavigator (NeurIPS 2025) Fisher/alignment score selected
early layers 2-6, 2-7+22, and 2-10+21+22. On this language behavior those
early-only sets did **not** transfer:

| top-K layers | French |
|---|---:|
| K=5 (2-6) | 15.0% |
| K=7 (2-7, 22) | 43.3% |
| K=10 (2-10, 21, 22) | 60.0% |

The method was evaluated and rejected for this target; the final arm uses a
late-layer range selected by measurement. The negative result is recorded so
the next producer does not repeat it.

## What this establishes

- The canonical v5 reader and reference applier run real `basis` files.
- The v5 target math is exact at `mix=1`; the earlier residual was a probe
  bug.
- v5 can beat v4 add on French delivery at matched displacement.
- Layer scope is the dominant collateral-damage control on LFM3.
- English preservation is still unsolved; a language-input gate cannot fix
  this benchmark because the prompts are English and the target is French
  output.

## Attribution

- **LayerNavigator**: Zhang et al., *LayerNavigator: Steering Language Models
  with Layer-Selective Activation Vectors*, NeurIPS 2025,
  arXiv:2509.12989. Evaluated for layer selection; not adopted because its
  top-K early-layer sets underperformed on this target.
- **Dose/capability-frontier protocol**: *How Far Can You Steer? A Capability
  Frontier for Activation Steering*, arXiv:2608.08300. Used to compare v4
  and v5 at matched coordinate displacement rather than at equal nominal
  alpha.
- **DSAS / CAST**: arXiv:2512.03661 and ICLR 2025 (arXiv:2409.05907) were
  reviewed for conditional gating. They are not applied here: a per-token
  French-vs-English gate would refuse to steer English prompts, which is the
  opposite of this demo's target.

## Caveats

- 10 French and 10 English quality documents; single model; one engine.
- `basis` is the qualified v5 path. `set` was exercised by the reference
  tests but is not qualified on hix2.
- No request-level gate is used. The reported English PPL is an ungated
  steer.
- A/B artifacts and the best vector are in `artifacts/`.

## Reproduce

```bash
cd lfm3-glp-tuner
.venv/bin/python scripts/quality_ab.py \
  --model ~/models/LFM3-1.7B \
  --v4 runs/french-add.gguf \
  --v5 runs/french-v5-basis-late12-mix0p75.gguf \
  --corpus data/quality/french_corpus.jsonl \
  --probe-layer 12 \
  --out runs/ab_quality_fr_late12-mix0p75.json
```

Reference conformance:

```text
test_glp.py 23 tests OK
test_glp_v5.py 10 tests OK
test_gate.py 11 tests OK
tools/captain-vector self-test 0 failures (gguf/torch env)
```
