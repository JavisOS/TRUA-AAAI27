import argparse
import gzip
import json
import os
from pathlib import Path
from trua.analysis.runtime import write_json

DEFAULT_RECIPES = Path(__file__).resolve().parents[2] / 'configs/entity_path/clutrr_paired.json'

def run(args):
    seed, fraction, out = args.seed, args.fraction, args.out
    from trua.cli.train_entity_path import main
    assert not (out/'progress.json').exists() and not (out/'metrics.json').exists(),'Refuse overwrite'
    out.mkdir(parents=True,exist_ok=True)
    os.environ['TRUA_CHECKPOINT_DIR']=str(out)
    os.environ['TRUA_ANNOTATION_FRACTION']=str(fraction)
    os.environ['TRUA_ENFORCE_PAPER_SPLITS']='1'
    config = json.loads(args.recipes.read_text())['trua']
    config.update(root=str(args.data_root), external_validation_root=str(args.data_root),
                  model_name_or_path=args.model, seed=seed, gpus=args.gpu,
                  metrics_out=str(out/'metrics.json'))
    write_json(out/'input_config.json',config)
    import sys
    config_path=out/'training_config.json'
    write_json(config_path,config)
    sys.argv=['partial_train','--config',str(config_path)]
    main()
    # Export per-question selections from the fixed selected checkpoint, then
    # report Transition@1 on both the full test set and held-out lengths4..10.
    import torch
    from trua.analysis.evaluate import entity
    payload=torch.load(out/'selected.pt',map_location='cpu',weights_only=False)
    extended=entity(payload,out);del payload
    write_json(out/'extended_metrics.json',extended)
    heldout=[]
    with gzip.open(out/'entity_predictions.jsonl.gz','rt') as f:
        for line in f:
            row=json.loads(line)
            if 4<=row['official_length']<=10:heldout.append(row)
    metrics=json.loads((out/'metrics.json').read_text())
    hits=sum(r['transition_hits'] for r in heldout);total=sum(r['transition_total'] for r in heldout)
    metrics['test'].update(held_out_transition_at_1=hits/total,held_out_transition_hits=hits,held_out_transition_total=total)
    write_json(out/'metrics.json',metrics)
    assert len(list((out/'checkpoints').glob('epoch_*.pt')))==10
    write_json(out/'complete.json',{'complete':True,'seed':seed,'fraction':fraction,'all_epoch_checkpoints':10})

if __name__=='__main__':
    p = argparse.ArgumentParser(description='Train CLUTRR with a nested subset of intermediate annotations.')
    p.add_argument('--seed', type=int, choices=(0, 1, 42), required=True)
    p.add_argument('--fraction', type=float, choices=(0.1, 0.3, 1.0), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=Path('data'))
    p.add_argument('--model', default='microsoft/deberta-v3-base')
    p.add_argument('--gpu', default='0')
    p.add_argument('--recipes', type=Path, default=DEFAULT_RECIPES)
    args = p.parse_args()
    if not args.data_root.is_dir():
        p.error(f'Dataset not found: {args.data_root}. See docs/DATA.md.')
    run(args)
