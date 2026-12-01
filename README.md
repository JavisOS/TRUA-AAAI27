# Transition-Regularized Unit Attention: Goal-Conditioned Selection for Multi-Step Reasoning over Text

Code for the AAAI-27 paper. [Project repository](https://github.com/JavisOS/TRUA-AAAI27)

**Yao Wang, Katsumi Inoue, Weiqun Wang, Kun Gao**

TRUA learns a **goal-conditioned distribution over transitions between reasoning
units**. The same framework handles ordered entity paths in CLUTRR and sets of
supporting propositions in ProofWriter and RuleTaker. The unit attention layer
pairs content aggregation with goal-guided selection. Path and evidence
annotations can supervise the selection distribution during training. We
evaluate answer accuracy and reference alignment, including whether the ranked
units cover every premise of a reference proof.

![TRUA architecture](docs/assets/trua_overview.svg)

## Install

Use Python 3.10 and a PyTorch build appropriate for your CUDA environment.
Clone the repository and install the dependencies.

```bash
git clone https://github.com/JavisOS/TRUA-AAAI27.git
cd TRUA-AAAI27
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The reference runs used PyTorch 2.9.1 and Transformers 4.57.4.
[Exact package versions](requirements-paper.txt) and an optional Conda
environment [specification](environment.yml) are available. See
[Data preparation](docs/DATA.md) for the official CLUTRR, ProofWriter and
RuleTaker sources, archive versions and directory layout. Model and benchmark
files are obtained separately from their respective providers. Run

```bash
python scripts/data/check_data.py --data-root data
```

DAT experiments require the [official Dual Attention implementation](https://github.com/awni00/dual-attention)
at its pinned revision. Install it as a separate dependency:

```bash
git clone https://github.com/awni00/dual-attention.git third_party/dual-attention
git -C third_party/dual-attention checkout dce218cbf5ec9aa7f90687c1323050a1fba17966
python -m pip install "einops>=0.7,<1"
export TRUA_DUAL_ATTENTION_ROOT="$PWD/third_party/dual-attention"
```

The base configuration uses public backbone identifiers. Most experimental
entry points accept a local checkpoint path through `--model`, and the matrix
runners support `--backbone` overrides. GPU training commands write their
new run outputs under `outputs/` in the examples below.

## Main experiments

The matrices below run the encoder and TRUA on four backbones and three seeds.
Add `dual_attention` to `--cores` to include the adapted DAT baseline.

```bash
python scripts/matrices/clutrr_backbone_core.py --data-root data --gpus 0 \
  --cores encoder trua --output-root outputs/clutrr_matrix

python scripts/matrices/proposition_backbone_core.py --data-root data --gpus 0 \
  --datasets proofwriter ruletaker --cores encoder trua \
  --output-root outputs/proposition_matrix

python scripts/matrices/aggregate_results.py \
  --clutrr-root outputs/clutrr_matrix --proposition-root outputs/proposition_matrix \
  --output-json outputs/main_results.json --output-markdown outputs/main_results.md \
  --output-tex outputs/main_results.tex
```

CLUTRR trains on official lengths 2–3, selects on lengths 4–10 of an
independent development set, and evaluates the official test split. Published
RuleTaker comparisons use a binary label space. The matrix uses the original
QDep 1–2 development selection protocol. To see single-run defaults, consult
[configs](configs) and the installed commands `trua-train-entity-path`,
`trua-train-entity-baseline`, and `trua-train-proposition`.

## CLUTRR core by supervision

A and D use TRUA. B and C use the adapted DAT. A and C include path and
relation-edge supervision. B and D use the answer loss. This runner retains
the model implementations, renamed input views, split fingerprints, and
checkpoint selection rule used for the four groups.

```bash
for seed in 0 1 42; do
  for group in A B C D; do
    python scripts/clutrr/core_supervision.py --data-root data \
      --group "$group" --seed "$seed" --out "outputs/core_supervision/${group}_seed${seed}"
  done
done
```

## ProofWriter matched controls and support coverage

This BERT comparison keeps the dataset, training schedule and query anchor
fixed. The content and DAT controls use the same evidence objective as TRUA.
The paired analysis additionally uses annotated support sets and a logic-checked
premise-deletion diagnostic. The coverage curve compares TRUA and the matched
content control on the fixed 8,498-example subset and reports budgets 1–32.
The matched DAT runner also exports ranked supports and per-example coverage
at 3, 5, and 10.

```bash
PW=data/proofwriter/raw/proofwriter-dataset-V2020.12.3
python -m trua.analysis.prepare --root "$PW" --out outputs/proofwriter_prepared
for seed in 0 1 42; do
  for method in trua content_matched dat_matched; do
    python scripts/proofwriter/train_matched.py --data-root "$PW" \
      --method "$method" --seed "$seed" --out-root outputs/proofwriter_matched
    python -m trua.analysis.evaluate --prepared outputs/proofwriter_prepared \
      --run "outputs/proofwriter_matched/proofwriter_bert_${method}_seed${seed}"
  done
done
python -m trua.analysis.paired_evaluation \
  --config configs/proposition_evidence/proofwriter_analysis.json --data-root "$PW" \
  --out outputs/proofwriter_analysis
python scripts/proofwriter/complete_support.py --run-root outputs/proofwriter_matched \
  --prepared outputs/proofwriter_prepared --paired outputs/proofwriter_analysis \
  --out outputs/proofwriter_coverage
```

To redraw the archived curve from its aggregate CSV:

```bash
python scripts/proofwriter/complete_support.py \
  --from-csv artifacts/proofwriter/complete_support_curve.csv \
  --out outputs/coverage_figure
```

## RuleTaker development protocols

Both protocols train on query depths 1–2 and evaluate on 1–5. Run the first
command for the original QDep 1–2 checkpoint selection. For the QDep 3–5
checkpoint selection, prepare a separate development set and remove overlapping
or repeated theories. This protocol uses development labels at the target depths.

```bash
python scripts/matrices/proposition_backbone_core.py --data-root data --gpus 0 \
  --datasets ruletaker --cores encoder trua dual_attention \
  --output-root outputs/ruletaker_shallow_dev
RT=data/rule-reasoning-dataset-V2020.2.5.0/original
python scripts/ruletaker/prepare_depth_dev.py --root "$RT" --output outputs/ruletaker_depth_dev.json
for seed in 0 1 42; do
  for core in trua encoder dual_attention self_attention; do
    python scripts/ruletaker/train_depth_dev.py --root "$RT" \
      --data-audit outputs/ruletaker_depth_dev.json --core "$core" \
      --seed "$seed" --out "outputs/ruletaker_deep_dev/${core}_seed${seed}"
  done
done
```

The deep development runner's `self_attention` setting is the query-anchored
content control with matched evidence supervision.

## CLUTRR noise and partial annotations

The four noise conditions are separately released test populations at
lengths 2–3. Train the fixed DeBERTa-v3 controls first to produce the selected
checkpoints consumed by the evaluator.

```bash
python scripts/data/prepare_supplemental.py clutrr-noise \
  --archive data/data_publish.zip --out outputs/clutrr_noise_data
for seed in 0 1 42; do
  for method in trua content_matched vanilla; do
    python scripts/clutrr/train_controls.py --method "$method" --seed "$seed" \
      --out-root outputs/clutrr_controls
  done
done
python scripts/clutrr/noise_eval.py --noise-root outputs/clutrr_noise_data \
  --run-root outputs/clutrr_controls --out outputs/clutrr_noise

for seed in 0 1 42; do
  for fraction in 0.1 0.3 1.0; do
    python scripts/clutrr/partial_annotations.py --seed "$seed" --fraction "$fraction" \
      --out "outputs/partial_annotations/f${fraction}_seed${seed}"
  done
done
```

Partial annotation experiments keep answer supervision for every example and
apply path and edge losses to a fixed nested subset of training rows.
Official noise tests report both per-length and pooled scores.

## Appendix comparisons

**GFaiR three-class split.** This entry point trains TRUA on the official
[GFaiR RuleTaker-3ext-sat release](https://github.com/spirit-moon-fly/GFaiR/tree/e3669d04fdb15d6b915142271f4b14c98f4637c8/data/ruletaker_3ext_sat),
using the complete 25,785-question three-class test split. Preparation joins
eligible reference annotations from ProofWriter OWA depth-3ext while keeping
the GFaiR labels. For the original GFaiR system, see the
[authors' implementation and instructions](https://github.com/spirit-moon-fly/GFaiR).

```bash
PW=data/proofwriter/raw/proofwriter-dataset-V2020.12.3
python scripts/data/prepare_supplemental.py gfair \
  --gfair-root data/ruletaker_3ext_sat --proofwriter-meta-root "$PW/OWA/depth-3ext" \
  --out outputs/gfair_prepared
for seed in 0 1 42; do
  python scripts/external/train_gfair_split.py --prepared outputs/gfair_prepared \
    --seed "$seed" --out "outputs/gfair/seed_${seed}"
done
```

**CREST-style CLUTRR.** The independent DeBERTa-v3 control adapts the
[counterfactual training idea](https://doi.org/10.1016/j.ipm.2025.104418) to
CLUTRR with renamed and reversed-query examples. It uses the same training
lengths, development population, and official test questions as the matched
TRUA comparison.

```bash
for seed in 0 1 42; do
  python scripts/external/crest_matched.py --data-root data --seed "$seed" \
    --out "outputs/crest_matched/seed_${seed}"
done
```

## Citation and license

Cite the AAAI-27 paper using [CITATION.bib](CITATION.bib). The original code is
available under the [MIT License](LICENSE). External datasets, model weights,
and dependencies retain their respective licenses.
