"""Frozen-checkpoint A/B evaluation from previously reload-verified predictions.

Reuses complete model forwards, including rebuilt deletion inputs. No checkpoint
selection, training, ensembling, or alteration of the frozen evaluation pool.
"""

import argparse
import gzip
import hashlib
import json
import os
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from trua.datasets._proposition_benchmarks import load_proofwriter
from trua.analysis.paired_statistics import (
    cluster_bootstrap_difference, paired_summary,
    summarize_aligned_metrics, summarize_deletions,
)
from trua.analysis.logic import closure, label, parse_atom, theory


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(samples):
    digest = hashlib.sha256()
    for sample in samples:
        record = {key: sample.get(key) for key in ('id', 'context', 'query', 'label', 'depth', 'evidence_labels')}
        digest.update(json.dumps(record, sort_keys=True, ensure_ascii=True).encode())
        digest.update(b'\n')
    return digest.hexdigest()


def content_hash(text):
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()


def read_rows(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def check_prediction(row, source):
    assert row['label'] == source['label'] and row['depth'] == source['depth']
    probabilities = np.asarray(row['probabilities'])
    assert probabilities.shape == (3,) and np.isfinite(probabilities).all()
    assert int(probabilities.argmax()) == row['prediction']
    assert row['correct'] == int(row['prediction'] == source['label'])


def support_metrics(row, sample, annotation):
    weights = row['selection_weights']
    evidence = [i for i, value in enumerate(sample['evidence_labels']) if value]
    proofs = annotation['proof_sets']
    assert len(weights) == len(sample['sentences']) == len(annotation['sentence_ids'])
    assert row['evidence_indices'] == evidence and row['reference_proof_sets'] == proofs
    assert all(proof and all(0 <= i < len(weights) for i in proof) for proof in proofs)
    ordered = sorted(range(len(weights)), key=lambda i: (-weights[i], i))
    values = {'answer_accuracy': row['correct'], 'evidence_at_1': np.nan, 'complete_support_at_10': np.nan}
    if evidence:
        values['evidence_at_1'] = int(ordered[0] in evidence)
        assert values['evidence_at_1'] == row['evidence_at_1']
    if proofs:
        values['complete_support_at_10'] = int(any(set(proof) <= set(ordered[:10]) for proof in proofs))
        assert values['complete_support_at_10'] == row['complete_support_at_10']
    return values


def evaluate(config, out, progress):
    seeds = config['seeds']
    models = ['trua', 'content_matched']
    run_root, prepared, raw_root = map(Path, (config['run_root'], config['prepared_root'], config['data_root']))
    repetitions, stat_seed = config['bootstrap_repetitions'], config['bootstrap_seed']
    provenance, shared_splits, shared_config, shared_selection_rule = {}, None, None, None
    prepared_audit = json.loads((prepared / 'audit.json').read_text())
    assert sha(prepared / 'interventions.jsonl') == prepared_audit['interventions_sha256']
    progress('checkpoint_and_cache_audit')
    caches, metrics = {}, {}
    expected_fields = ['model_name', 'batch_size', 'epochs', 'lr', 'lambda_evidence', 'max_len', 'max_sents', 'train_depths', 'test_depths', 'freeze_encoder', 'allow_input_truncation', 'use_query_anchor']
    for model in models:
        for seed in seeds:
            run = run_root / f'proofwriter_bert_{model}_seed{seed}'
            complete = json.loads((run / 'complete.json').read_text())
            metadata = json.loads((run / 'metrics.json').read_text())
            args = json.loads((run / 'input_config.json').read_text())
            assert complete['complete'] and complete['reload_verified']
            assert metadata['task_labels']['num_labels'] == 3 and args['seed'] == seed
            assert args['batch_size'] == 16 and args['use_query_anchor'] and args['lambda_evidence'] == 1
            assert args['core_type'] == ('trua' if model == 'trua' else 'self_attention')
            assert args['use_goal_guidance'] == (model == 'trua')
            assert metadata['randomness'] == {'model_initialization_seed': seed, 'data_order_seed': seed + 271828, 'optimization_seed': seed + 314159}
            extended = json.loads((run / 'extended_metrics.json').read_text())
            assert extended['reload_verified'] and extended['prepared_audit']['interventions_sha256'] == prepared_audit['interventions_sha256']
            comparable = {field: args[field] for field in expected_fields}
            if shared_config is None:
                shared_config, shared_splits = comparable, metadata['split_records']
                shared_selection_rule = metadata['selection_rule']
            assert comparable == shared_config and metadata['split_records'] == shared_splits
            assert metadata['selection_rule'] == shared_selection_rule
            assert complete['selected_epoch'] == metadata['selected_epoch']
            files = ['selected.pt', 'metrics.json', 'input_config.json', 'complete.json', 'extended_metrics.json', 'predictions-depth-3.jsonl.gz', 'predictions-depth-5.jsonl.gz', 'intervention_predictions.jsonl.gz']
            provenance[f'{model}:{seed}'] = {
                'directory': str(run), 'selected_epoch': metadata['selected_epoch'],
                'selection_rule': metadata['selection_rule'],
                'files': {name: {'bytes': (run / name).stat().st_size, 'sha256': sha(run / name)} for name in files},
            }
            caches[model, seed] = {depth: read_rows(run / f'predictions-depth-{depth}.jsonl.gz') for depth in (3, 5)}
            caches[model, seed]['edits'] = read_rows(run / 'intervention_predictions.jsonl.gz')
            metrics[model, seed] = metadata
            progress('checkpoint_and_cache_audit', run=f'{model}:{seed}')

    progress('A_align_and_recompute')
    samples, annotations, raw_items, source_lookup = {}, {}, {}, {}
    for depth in (3, 5):
        samples[depth] = load_proofwriter(raw_root, [depth], 'test', None)
        assert fingerprint(samples[depth]) == shared_splits['tests'][f'depth-{depth}']['sha256']
        annotations[depth] = json.loads((prepared / f'annotations-depth-{depth}.json').read_text())
        raw_path = raw_root / 'OWA' / f'depth-{depth}' / 'meta-test.jsonl'
        with raw_path.open() as stream:
            raw_items[depth] = {item['id']: item for item in map(json.loads, stream)}
        for sample in samples[depth]:
            source_lookup[depth, sample['id']] = sample

    deep, seen, duplicates = [], {}, []
    for depth in (3, 5):
        for source in samples[depth]:
            if source['label'] not in (0, 1) or source['depth'] not in (3, 4, 5):
                continue
            identity = (content_hash(source['context']), ' '.join(source['query'].split()))
            key = (depth, source['id'])
            if identity in seen:
                previous = source_lookup[seen[identity]]
                assert previous['label'] == source['label'] and previous['depth'] == source['depth']
                duplicates.append({'removed': list(key), 'retained': list(seen[identity])})
            else:
                seen[identity] = key
                deep.append(key)
    contexts = [content_hash(source_lookup[key]['context']) for key in deep]
    assert len(deep) + len(duplicates) == config['expected_deep_before_deduplication']
    depths = np.array([source_lookup[key]['depth'] for key in deep])
    candidate_counts = np.array([len(source_lookup[key]['sentences']) for key in deep])
    proofs = [annotations[d][identity]['proof_sets'] for d, identity in deep]
    missing_proofs = [list(key) for key, proof in zip(deep, proofs) if not proof]
    if missing_proofs:
        raise ValueError(f'Deep T/F examples without evaluable proof sets: {missing_proofs[:5]}')
    min_support = np.array([min(map(len, proof)) for proof in proofs])
    diagnostic = (candidate_counts > 10) & (min_support <= 10)
    arrays = {model: defaultdict(list) for model in models}
    official = {model: defaultdict(list) for model in models}
    aligned_predictions = {}
    for model in models:
        for seed in seeds:
            indexed = {}
            for depth in (3, 5):
                rows = caches[model, seed][depth]
                assert [row['id'] for row in rows] == [row['id'] for row in samples[depth]]
                for row, source in zip(rows, samples[depth]):
                    check_prediction(row, source)
                    indexed[depth, row['id']] = row
                accuracy = np.mean([row['correct'] for row in rows])
                assert abs(accuracy - metrics[model, seed]['results'][f'depth-{depth}']['accuracy']) < 1e-10
                official[model][f'D{depth}'].append(float(accuracy))
            rows = [support_metrics(indexed[key], source_lookup[key], annotations[key[0]][key[1]]) for key in deep]
            for metric in rows[0]:
                arrays[model][metric].append([row[metric] for row in rows])
            aligned_predictions[model, seed] = indexed
    arrays = {model: {metric: np.asarray(values) for metric, values in items.items()} for model, items in arrays.items()}
    def subset(mask):
        return summarize_aligned_metrics({m: v[:, mask] for m, v in arrays['trua'].items()}, {m: v[:, mask] for m, v in arrays['content_matched'].items()}, seeds=seeds)
    a = {
        'n_deep_unique': len(deep), 'n_deep_before_deduplication': len(deep) + len(duplicates),
        'duplicate_context_questions': duplicates, 'depth_counts': dict(Counter(map(str, depths))),
        'n_context_clusters': len(set(contexts)), 'candidate_count_le_10': int((candidate_counts <= 10).sum()),
        'all_reference_supports_gt_10': int((min_support > 10).sum()),
        'empty_reference_support_sets': len(missing_proofs), 'nontrivial_diagnostic_n': int(diagnostic.sum()),
        'official_accuracy': {name: paired_summary(official['trua'][name], official['content_matched'][name], seeds) for name in ('D3', 'D5')},
        'deep_metrics': subset(np.ones(len(deep), dtype=bool)),
        'by_actual_depth': {str(depth): subset(depths == depth) for depth in (3, 4, 5)},
        'nontrivial_diagnostic': subset(diagnostic) if diagnostic.any() else None,
        'definition': 'Top ten sentence units cover all input supports of at least one fixed reference proof; query anchor/padding excluded. Three-way argmax retained.',
    }
    write_json(out / 'experiment_A_before_bootstrap.json', a)
    a['coverage_cluster_bootstrap'] = cluster_bootstrap_difference(
        arrays['trua']['complete_support_at_10'], arrays['content_matched']['complete_support_at_10'], contexts,
        repetitions=repetitions, seed=stat_seed,
        progress=lambda done, total: progress('A_cluster_bootstrap', done=done, total=total),
    )
    write_json(out / 'experiment_A.json', a)

    progress('B_validate_frozen_deletions')
    prepared_audit = json.loads((prepared / 'audit.json').read_text())
    assert sha(prepared / 'interventions.jsonl') == prepared_audit['interventions_sha256']
    groups = defaultdict(dict)
    with (prepared / 'interventions.jsonl').open() as stream:
        for source in map(json.loads, stream):
            if source['suite'] == 'deletion':
                assert source['condition'] not in groups[source['pair_id']]
                groups[source['pair_id']][source['condition']] = source
    pair_ids = sorted(groups)
    assert len(pair_ids) == config['expected_deletion_pairs']
    b_contexts, closure_cache = [], {}
    for identity in pair_ids:
        group = groups[identity]
        assert set(group) == {'original', 'critical_delete', 'irrelevant_delete'}
        original, decisive, irrelevant = (group[k] for k in ('original', 'critical_delete', 'irrelevant_delete'))
        depth = int(identity.split(':')[1].split('-')[1])
        source = source_lookup[depth, original['origin_id']]
        assert original['context'] == source['context'] and original['query'] == source['query']
        assert original['label'] in (0, 1) and decisive['label'] == 2 and irrelevant['label'] == original['label']
        assert original['query'] == decisive['query'] == irrelevant['query']
        reference = annotations[depth][original['origin_id']]
        item = raw_items[depth][reference['theory_id']]
        qid = original['origin_id'][len(item['id']) + 1:]
        query = parse_atom(item['questions'][qid]['representation'])
        critical, sham = original['removed_critical'], original['removed_control']
        assert critical.startswith('rule') == sham.startswith('rule')
        assert critical != sham
        for condition, removed in [('original', None), ('critical_delete', critical), ('irrelevant_delete', sham)]:
            variant = group[condition]
            expected = [sentence for unit, sentence in zip(reference['sentence_ids'], original['sentences']) if unit != removed]
            assert variant['sentences'] == expected and variant['context'] == ' '.join(expected)
            assert len(expected) == len(original['sentences']) - int(removed is not None)
            cache_key = depth, item['id'], removed
            if cache_key not in closure_cache:
                closure_cache[cache_key] = closure(*theory(item, removed=[] if removed is None else [removed]))
            assert label(closure_cache[cache_key], query) == variant['label']
        b_contexts.append(content_hash(original['context']))
    edits = {model: defaultdict(list) for model in models}
    for model in models:
        for seed in seeds:
            rows = {row['id']: row for row in caches[model, seed]['edits'] if row['suite'] == 'deletion'}
            assert len(rows) == 3 * len(pair_ids)
            for condition in ('original', 'critical_delete', 'irrelevant_delete'):
                values = []
                for identity in pair_ids:
                    source = groups[identity][condition]
                    row = rows[source['id']]
                    check_prediction(row, source)
                    assert row['pair_id'] == identity and row['condition'] == condition
                    if condition == 'original':
                        depth = int(identity.split(':')[1].split('-')[1])
                        assert row['prediction'] == aligned_predictions[model, seed][depth, source['origin_id']]['prediction']
                    values.append(row['correct'])
                edits[model][condition].append(values)
    edits = {model: {condition: np.asarray(values) for condition, values in parts.items()} for model, parts in edits.items()}
    b = summarize_deletions(
        edits['trua']['original'], edits['content_matched']['original'],
        edits['trua']['critical_delete'], edits['content_matched']['critical_delete'],
        edits['trua']['irrelevant_delete'], edits['content_matched']['irrelevant_delete'], b_contexts,
        seeds=seeds, repetitions=repetitions, seed=stat_seed,
        progress=lambda done, total: progress('B_cluster_bootstrap', done=done, total=total),
    )
    b['audit'] = {'frozen_interventions_sha256': prepared_audit['interventions_sha256'], 'model_independent_pool': True, 'all_three_labels_reverified_by_closure': True, 'matched_single_unit_deletions_of_same_type': True, 'original_predictions_match_clean_cache': True, 'n_original_contexts': len(set(b_contexts))}
    write_json(out / 'experiment_B.json', b)
    np.savez_compressed(out / 'aligned_arrays.npz', A_ids=np.asarray([f'D{d}:{i}' for d, i in deep]), A_contexts=np.asarray(contexts), B_ids=np.asarray(pair_ids), B_contexts=np.asarray(b_contexts), **{f'A_{model}_{metric}': values for model, parts in arrays.items() for metric, values in parts.items()}, **{f'B_{model}_{condition}': values for model, parts in edits.items() for condition, values in parts.items()})
    summary = {'experiment_A': a, 'experiment_B': b, 'run_provenance': provenance, 'shared_recorded_config': shared_config, 'shared_split_records': shared_splits, 'execution': 'Reuse reload-verified per-example forwards; no training or checkpoint reselection.', 'configuration': config}
    write_json(out / 'summary.json', summary)
    lines = ['TRUA matched A/B evaluation', 'All values: three-seed means with sample SD. Differences: TRUA minus content.']
    def append(name, value):
        t, c, delta = value['trua'], value['content_matched'], value['paired_difference']
        lines.append(f"{name}: TRUA {100*t['mean']:.4f} +/- {100*t['sample_std']:.4f}%; Content {100*c['mean']:.4f} +/- {100*c['sample_std']:.4f}%; difference {delta['mean_pp']:+.4f} +/- {delta['sample_std_pp']:.4f} pp; seeds {delta['per_seed_pp']}")
    for name, value in a['official_accuracy'].items():
        append('A '+name+' accuracy', value)
    for name, value in a['deep_metrics'].items():
        append('A deep '+name, value)
    for name, value in b['on_common_original_correct'].items():
        append('B common-correct '+name, value)
    append('B whole-pool J', b['whole_pool']['J'])
    lines += [f"B common-correct counts: {b['common_correct_n_by_seed']}", 'A coverage CI: '+json.dumps(a['coverage_cluster_bootstrap']), 'B P CI: '+json.dumps(b['P_cluster_bootstrap'])]
    (out / 'report.txt').write_text('\n'.join(lines)+'\n')
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--data-root', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'complete.json').exists():
        raise RuntimeError('Refusing to overwrite a completed evaluation')
    started = time.time()
    config = json.loads(args.config.read_text())
    for key, override in (('run_root', args.run_root),
                          ('prepared_root', args.prepared),
                          ('data_root', args.data_root)):
        if override is not None:
            config[key] = str(override)
    def progress(phase, **extra):
        record = {'status': 'running', 'phase': phase, 'pid': os.getpid(), 'started_at': started, 'updated_at': time.time(), 'elapsed_seconds': time.time()-started, **extra}
        write_json(args.out / 'progress.json', record)
        print(json.dumps(record), flush=True)
    try:
        evaluate(config, args.out, progress)
    except Exception:
        error = traceback.format_exc()
        write_json(args.out / 'failed.json', {'failed_at': time.time(), 'error': error})
        write_json(args.out / 'progress.json', {'status': 'failed', 'error': error, 'updated_at': time.time()})
        raise
    finished = time.time()
    complete = {'status': 'complete', 'started_at': started, 'finished_at': finished, 'elapsed_seconds': finished-started, 'bootstrap_repetitions': config['bootstrap_repetitions'], 'bootstrap_seed': config['bootstrap_seed']}
    write_json(args.out / 'complete.json', complete)
    write_json(args.out / 'progress.json', complete)
    print(json.dumps(complete), flush=True)


if __name__ == '__main__':
    main()
