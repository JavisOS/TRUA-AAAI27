"""Annotation subsets, checkpoint export and development diagnostics."""
import hashlib
import json
import math
import os
import random
from pathlib import Path

import torch
from trua.analysis.runtime import write_json


def identity(row):
    return hashlib.sha256(json.dumps([row['story'], row['query'], row['target_id']],
                                    sort_keys=True).encode()).hexdigest()


def annotate_training(dataset, args):
    value = os.environ.get('TRUA_ANNOTATION_FRACTION')
    if value is None:
        return
    fraction = float(value)
    if fraction not in (0.1, 0.3, 1.0):
        raise ValueError('Annotation fraction must be 0.1, 0.3, or 1.0.')
    sample_seed = 20261030 + args.seed
    content_ids = [identity(row) for row in dataset.data]
    ids = [f'{i}:{value}' for i,value in enumerate(content_ids)]
    permutation = list(range(len(ids)))
    random.Random(sample_seed).shuffle(permutation)
    selected = set(permutation[:math.floor(len(ids) * fraction)])
    for i, row in enumerate(dataset.data):
        row['aux_supervised'] = i in selected
    write_json(Path(os.environ['TRUA_CHECKPOINT_DIR'])/'annotation_subset.json', {
        'fraction': fraction, 'sample_seed': sample_seed, 'n_train': len(ids),
        'n_annotated': len(selected), 'annotated_ids': [ids[i] for i in sorted(selected)],
        'nested_subsets': True,
        'sampling_unit':'Ordered training row; original duplicate rows retained to match main training',
        'duplicate_content_rows':len(content_ids)-len(set(content_ids)),
        'normalization': 'Original auxiliary losses average over annotated hops/edges in each batch; zero if none.',
        'answer_supervision': 'All examples, original and renamed views, unchanged.',
    })


def mask_auxiliary(batch, original_batch):
    if 'TRUA_ANNOTATION_FRACTION' not in os.environ:
        return batch
    masked = batch.copy()
    flags = torch.tensor([row['aux_supervised'] for row in original_batch['raw_batch']],
                         device=batch['path_node_ids'].device, dtype=torch.bool)
    for name in ('path_node_ids', 'path_rel_ids'):
        masked[name] = batch[name].clone()
        masked[name][~flags] = -1
    return masked


def save_entity_epoch(model, optimizer, args, epoch, splits, history, data_generator):
    if 'TRUA_ANNOTATION_FRACTION' not in os.environ:
        return
    root = Path(os.environ['TRUA_CHECKPOINT_DIR'])
    target = root/'checkpoints'/f'epoch_{epoch}.pt'
    target.parent.mkdir(exist_ok=True)
    assert not target.exists(), 'Never overwrite an existing epoch checkpoint'
    payload = {'kind':'entity_trua', 'args':vars(args), 'epoch':epoch,
               'selected_epoch':epoch, 'split_records':splits,
               'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
               'optimizer':optimizer.state_dict(), 'random_state':random.getstate(),
               'torch_rng':torch.get_rng_state(), 'cuda_rng':torch.cuda.get_rng_state_all(),
               'data_order_rng':data_generator.get_state()}
    temporary = target.with_suffix('.tmp')
    torch.save(payload, temporary); temporary.replace(target)
    write_json(root/'validation_history.json', history)


def shallow_diagnostic_data(args, data):
    # Diagnostics only. The primary deep-dev membership and order stay exact.
    from trua.experiments.ruletaker_depth_dev import load_samples, canonical_context
    candidates = load_samples(args.root, [1,2], 'dev', [1,2])
    forbidden = {canonical_context(r) for name in ('train','test','dev') for r in data[name]}
    contexts = {}
    for row in candidates:
        key = canonical_context(row)
        if key in forbidden:
            continue
        # Keep every question of the first occurrence of a theory; exclude repeated theory IDs.
        contexts.setdefault(key, row['context_id'])
    rows = [r for r in candidates if contexts.get(canonical_context(r)) == r['context_id']]
    assert len({r['id'] for r in rows}) == len(rows)
    assert {r['depth'] for r in rows} == {1,2}
    write_json(args.out/'diagnostic_dev_audit.json', {
        'before':len(candidates), 'after':len(rows), 'retained_ids':[r['id'] for r in rows],
        'excluded_question_count':len(candidates)-len(rows),
        'role':'QDep1-2 diagnostics only; never used to select a checkpoint',
        'deduplication':'Canonical context, excluding train/test/primary deep dev; first theory ID retained',
    })
    return rows


def evaluate_without_rng_effect(model, loader, device, labels):
    from trua.adapters.proposition_evidence.pipeline import evaluate
    py_state = random.getstate()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all()
    try:
        return evaluate(model, loader, device, labels)
    finally:
        random.setstate(py_state); torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state_all(cuda_states)
