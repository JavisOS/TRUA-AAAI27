# Data Preparation

TRUA does not redistribute benchmark data. Download each dataset from its
original provider and keep all extracted files outside version control.

## Expected Layout

```text
data/
  data_089907f8/
    1.2,1.3_train.csv
    1.2_test.csv
    ...
    1.10_test.csv
  data_db9b8f04/
    1.2,1.3,1.4_train.csv
    1.2_test.csv
    ...
    1.10_test.csv
  proofwriter/raw/proofwriter-dataset-V2020.12.3/
    OWA/
  rule-reasoning-dataset-V2020.2.5.0/original/
```

All commands accept a different root, so the datasets may also remain in a
shared storage location. Pass that location through `--data-root` or `--root`;
do not edit source files to insert machine-specific paths.

## CLUTRR

- Official repository: <https://github.com/facebookresearch/clutrr>
- Pre-generated paper data:
  <https://drive.google.com/file/d/1SEq_e1IVCDDzsBIBhoUQ5pOVH5kxRoZF/view>
- Formal task configuration: `data_089907f8`
- Independent checkpoint-development configuration: `data_db9b8f04`

Download `data_publish.zip` from the linked Google Drive page. After
extraction, place the two configuration directories directly under `data/` as
shown above. The training code reads the original CSV files; it does not use
the reformatted Hugging Face version of CLUTRR.

The paper's controlled matrix trains on official lengths 2 and 3, selects a
checkpoint with the nonoverlapping development configuration, and evaluates
the official length-2--10 test files once. The development configuration is
deduplicated against the formal training and test examples.

After extraction, audit identities and overlap:

```bash
python scripts/audits/clutrr_validation_split.py \
  --formal data/data_089907f8 \
  --development data/data_db9b8f04 \
  --output outputs/clutrr_split_audit.json
```

## ProofWriter

- Dataset archive:
  <https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip>

Extract the archive so that its `OWA/` directory appears at the path shown
above. The paper trains on depths 0, 1, and 2 and evaluates the official
depth-3 and depth-5 configurations. The proposition adapter preserves the
False/True/Unknown label space.

## RuleTaker

- Official repository: <https://github.com/allenai/ruletaker>
- Dataset archive:
  <https://aristo-data-public.s3-us-west-2.amazonaws.com/ruletaker/rule-reasoning-dataset-V2020.2.5.zip>

Extract `rule-reasoning-dataset-V2020.2.5.0` under `data/`. The paper trains
with query depths 1 and 2 and evaluates query depths 1 through 5.

## Layout Check

Before running the audits or training commands, verify the extracted files:

```bash
python scripts/data/check_data.py --data-root data
```

The checker does not download or modify data. It reports missing directories
and files together with the corresponding official source.

## Optional Proposition Split Check

```bash
python scripts/audits/proposition_splits.py \
  --data-root data \
  --output outputs/proposition_split_audit.json
```

The check records split sizes, label counts, overlap, evidence coverage, and
the maximum number of candidate sentences. It does not tokenize every sample
and never modifies benchmark files.

## Additional evaluation views

- Keep the official CLUTRR archive as `data/data_publish.zip` for the
  four length-2–3 noise test populations. The supplemental preparation entry
  point extracts only the specified official CSV members.
- For the separate three-class experiment, obtain `train.jsonl`, `dev.jsonl`,
  and `test.jsonl` from the
  [GFaiR RuleTaker-3ext-sat release](https://github.com/spirit-moon-fly/GFaiR/tree/e3669d04fdb15d6b915142271f4b14c98f4637c8/data/ruletaker_3ext_sat).
  Place them under `data/ruletaker_3ext_sat/`. Preparation creates a new
  directory using these three files and ProofWriter's OWA depth-3ext metadata.
- ProofWriter support ranking and deletion inputs are derived by the
  preparation and checkpoint evaluation commands in [the README](../README.md).
