"""Launch the fixed single-seed recipes used by the paper analyses."""

import argparse
import json
import os
import sys
from pathlib import Path

from trua.analysis.runtime import write_json

CLUTRR_METHODS = ('trua', 'vanilla', 'content_matched', 'dat', 'dat_matched', 'edge_only')
PROOFWRITER_METHODS = ('trua', 'vanilla', 'content_matched', 'dat_matched')
CLUTRR_ROOT = Path("data")
PROOFWRITER_ROOT = Path("data/proofwriter/raw/proofwriter-dataset-V2020.12.3")


def arguments(task, repository):
    is_clutrr = task == 'clutrr'
    family = 'entity_path' if is_clutrr else 'proposition_evidence'
    parser = argparse.ArgumentParser(description=f'Train one fixed {task} paper recipe.')
    parser.add_argument('--method', choices=CLUTRR_METHODS if is_clutrr else PROOFWRITER_METHODS, required=True)
    parser.add_argument('--seed', type=int, choices=(0, 1, 42), required=True)
    parser.add_argument('--data-root', type=Path, default=CLUTRR_ROOT if is_clutrr else PROOFWRITER_ROOT)
    parser.add_argument('--model', default='microsoft/deberta-v3-base' if is_clutrr else 'bert-base-uncased')
    parser.add_argument('--gpu', default='0', help='GPU ID used by the CLUTRR trainer.')
    parser.add_argument('--out-root', type=Path, required=True)
    parser.add_argument('--recipes', type=Path, default=repository/'configs'/family/f'{task}_paired.json')
    args = parser.parse_args()
    return args


def train(task, repository):
    args = arguments(task, repository)
    if not args.data_root.is_dir():
        raise FileNotFoundError(f'Dataset not found: {args.data_root}. See docs/DATA.md.')
    recipe = json.loads(args.recipes.read_text())[args.method]
    if task == 'clutrr':
        out = args.out_root / f'clutrr_deberta_{args.method}_seed{args.seed}'
        recipe.update(root=str(args.data_root), external_validation_root=str(args.data_root),
                      model_name_or_path=args.model, gpus=args.gpu,
                      metrics_out=str(out/'metrics.json'), seed=args.seed)
        if args.method in {'trua', 'edge_only'}:
            from trua.cli.train_entity_path import main as entry
        else:
            from trua.cli.train_entity_baseline import main as entry
    else:
        from trua.cli.train_proposition import main as entry
        out = args.out_root / f'proofwriter_bert_{args.method}_seed{args.seed}'
        recipe.update(root=str(args.data_root), model_name=args.model, local_files_only=False,
                      out=str(out/'metrics.json'), seed=args.seed)
    out.mkdir(parents=True, exist_ok=False)
    config = out/'input_config.json'
    write_json(config, recipe)
    os.environ['TRUA_CHECKPOINT_DIR'] = str(out)
    os.environ['TRUA_ENFORCE_PAPER_SPLITS'] = '1'
    sys.argv = [sys.argv[0], '--config', str(config)]
    entry()
