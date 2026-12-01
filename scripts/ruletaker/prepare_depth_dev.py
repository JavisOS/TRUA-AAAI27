#!/usr/bin/env python3
"""Read-only RuleTaker deep-dev audit, independent of model code.

Only development theories are removed. Training and test populations are never
changed. The model loader's text and labels are preserved exactly; normalization
below is solely for detecting duplicate/leaking contexts, not model input.
"""
import argparse
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_ROOT = Path('data/rule-reasoning-dataset-V2020.2.5.0/original')
OLD_FINGERPRINTS = {
    'train': '202e1b6675976a7bfe5791ea1b6c382cb661258acb5f8dace4542d109e991e57',
    'test': 'ecf855433f9c0ad8b90b596e9898be9e3ee038152a42044872f70b238eb22106',
}
CONTEXT_KEYS = ('context_id', 'context_raw_ordered', 'context_norm_multiset', 'context_norm_set')
QUESTION_KEYS = ('id', 'ordered', 'canonical')


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def json_hash(value):
    return sha_bytes(json.dumps(value, sort_keys=True, ensure_ascii=True).encode())


def norm(text):
    return ' '.join(text.casefold().strip().rstrip('.!?').split())


def context_hashes(context, sentences):
    """Ignore question/label/IDs; multiset retains repeated input sentences."""
    sentences = sentences or [s.strip() for s in re.split(r'(?<=[.!?])\s+', context.replace('$query$', ' ')) if s.strip()]
    normalized = [norm(sentence) for sentence in sentences]
    return {
        'context_raw_ordered': json_hash(context),
        'context_norm_multiset': json_hash(sorted(normalized)),
        'context_norm_set': json_hash(sorted(set(normalized))),
    }


def load(root, dirs, split, depths, file_meta):
    rows, theories = [], []
    for depth_dir in dirs:
        path = root / f'depth-{depth_dir}' / f'meta-{split}.jsonl'
        blob = path.read_bytes()
        file_meta[str(path)] = {'sha256': sha_bytes(blob), 'bytes': len(blob)}
        for line_number, line in enumerate(blob.decode().splitlines(), 1):
            if not line.strip():
                continue
            item = json.loads(line)
            items = []
            for group in ('triples', 'rules'):
                items.extend((key, val.get('text', '')) for key, val in sorted(
                    item.get(group, {}).items(),
                    key=lambda pair: int(re.sub(r'\D', '', pair[0]) or 0)))
            sentences = [text for _, text in items if text]
            context = ' '.join(sentences) or item.get('theory', '')
            hashes = context_hashes(context, sentences)
            theory = {
                'theory_key': f'{path}:{line_number}', 'context_id': item.get('id', ''),
                'source': str(path), 'line': line_number, **hashes,
                'selected_question_ids': [], 'raw_question_count': len(item.get('questions', {})),
                'selected_depth_counts': Counter(),
            }
            for qid, question in item.get('questions', {}).items():
                depth = int(question.get('QDep', item.get('maxD', -1)))
                if depth not in depths:
                    continue
                answer = question.get('answer')
                if not isinstance(answer, bool) and str(answer).strip().lower() not in {
                    'true', 'false', 'yes', 'no', '1', '0', 'entailment', 'not entailment'}:
                    raise ValueError(f'Unexpected binary answer {answer!r} in {path}')
                label = int(answer) if isinstance(answer, bool) else int(str(answer).strip().lower() in {'true', 'yes', '1', 'entailment'})
                proof = question.get('proofs') or ''
                if not proof and question.get('proofsWithIntermediates'):
                    proof = ' '.join(str(p.get('representation', '')) for p in question['proofsWithIntermediates'])
                supports = set(re.findall(r'(?:triple|rule)\d+', proof))
                identity = f"{item.get('id', '')}_{qid}"
                query = question.get('question', '')
                record = {
                    'id': identity, 'context': context, 'query': query, 'label': label,
                    'depth': depth, 'evidence_labels': [int(key in supports) for key, _ in items],
                }
                rows.append({
                    'record': record, 'source': str(path), 'strategy': question.get('strategy', 'missing'),
                    'theory_key': theory['theory_key'], 'context_id': theory['context_id'], **hashes,
                    'ordered': json_hash([norm(context), norm(query)]),
                    'canonical': json_hash([sorted(set(norm(s) for s in sentences)), norm(query)]),
                })
                theory['selected_question_ids'].append(identity)
                theory['selected_depth_counts'][str(depth)] += 1
            theory['selected_depth_counts'] = dict(theory['selected_depth_counts'])
            theories.append(theory)
    return rows, theories


def fingerprints(rows):
    values = {}
    for name in ('trace_labels', 'evidence_labels'):
        digest = hashlib.sha256()
        for row in rows:
            record = dict(row['record'])
            record[name] = record.pop('evidence_labels')
            digest.update(json.dumps(record, sort_keys=True, ensure_ascii=True).encode())
            digest.update(b'\n')
        values[name] = digest.hexdigest()
    return values


def summarize(rows):
    by_depth = {}
    for depth in sorted(set(row['record']['depth'] for row in rows)):
        subset = [row for row in rows if row['record']['depth'] == depth]
        by_depth[str(depth)] = {
            'n': len(subset),
            'label_counts': dict(Counter(row['record']['label'] for row in subset)),
            'strategy_counts': dict(Counter(row['strategy'] for row in subset)),
        }
    n_theories = len(set(row['theory_key'] for row in rows))
    return {
        'n': len(rows), 'theory_instances': n_theories,
        'unique_theory_ids': len(set(row['context_id'] for row in rows)),
        'unique_contexts': {key: len(set(row[key] for row in rows)) for key in CONTEXT_KEYS[1:]},
        'fingerprints': fingerprints(rows),
        'question_id_order_sha256': json_hash([row['record']['id'] for row in rows]),
        'label_counts': dict(Counter(row['record']['label'] for row in rows)),
        'by_depth': by_depth,
        'duplicate_ids': len(rows) - len(set(row['record']['id'] for row in rows)),
        'duplicate_canonical_inputs': len(rows) - len(set(row['canonical'] for row in rows)),
        'duplicate_theory_instances_by_set': n_theories - len(set(row['context_norm_set'] for row in rows)),
        'sources': dict(Counter(row['source'] for row in rows)),
    }


def overlap(left, right, kinds=QUESTION_KEYS + CONTEXT_KEYS):
    result = {}
    for key in kinds:
        aa, bb = defaultdict(list), defaultdict(list)
        for rows, lookup in ((left, aa), (right, bb)):
            for row in rows:
                value = row['record']['id'] if key == 'id' else row[key]
                lookup[value].append(row['record']['id'])
        shared = sorted(aa.keys() & bb.keys())
        result[key] = {
            'unique_shared_keys': len(shared),
            'rows_on_left': sum(len(aa[value]) for value in shared),
            'rows_on_right': sum(len(bb[value]) for value in shared),
            'examples': [{'key': value, 'left': aa[value][:10], 'right': bb[value][:10]} for value in shared[:5]],
        }
    return result


def theory_overlap(left, right):
    result = {}
    for key in CONTEXT_KEYS:
        aa = {row[key] for row in left}
        bb = {row[key] for row in right}
        result[key] = {'unique_shared_keys': len(aa & bb)}
    return result


def filter_development(theories, protected):
    """Keep first whole theory in source order; never use any model outcome."""
    protected_keys = {
        name: {key: {theory[key] for theory in items} for key in CONTEXT_KEYS}
        for name, items in protected.items()
    }
    kept, removed, seen = [], [], {key: set() for key in CONTEXT_KEYS}
    for theory in theories:
        if not theory['selected_question_ids']:
            continue
        reasons = []
        for name, keys in protected_keys.items():
            if any(theory[key] in keys[key] for key in CONTEXT_KEYS):
                reasons.append(f'overlaps_{name}_source_context')
        if any(theory[key] in seen[key] for key in CONTEXT_KEYS):
            reasons.append('duplicate_development_theory')
        if reasons:
            removed.append({**theory, 'reasons': reasons})
        else:
            kept.append(theory)
            for key in CONTEXT_KEYS:
                seen[key].add(theory[key])
    return kept, removed


def build_audit(root):
    file_meta = {}
    train, train_theories = load(root, [1, 2], 'train', {1, 2}, file_meta)
    dev_before, dev_theories = load(root, [3, 5], 'dev', {3, 4, 5}, file_meta)
    test, test_theories = load(root, [1, 2, 3, 5], 'test', {1, 2, 3, 4, 5}, file_meta)
    kept, removed = filter_development(dev_theories, {'train': train_theories, 'test': test_theories})
    kept_keys = {theory['theory_key'] for theory in kept}
    dev = [row for row in dev_before if row['theory_key'] in kept_keys]
    sets = {'train': train, 'dev_deep_before': dev_before, 'dev_deep': dev, 'test': test}
    summaries = {name: summarize(rows) for name, rows in sets.items()}
    after = {a + '__' + b: overlap(sets[a], sets[b]) for a, b in itertools.combinations(('train', 'dev_deep', 'test'), 2)}
    before = {a + '__' + b: overlap(sets[a], sets[b]) for a, b in itertools.combinations(('train', 'dev_deep_before', 'test'), 2)}
    historical = {name: expected in summaries[name]['fingerprints'].values() for name, expected in OLD_FINGERPRINTS.items()}
    question_ids = [row['record']['id'] for row in dev]
    removed_ids = [qid for theory in removed for qid in theory['selected_question_ids']]
    selection = {
        'rule': 'Keep all selected QDep3–5 questions of the first non-overlapping theory in depth-3 then depth-5 file order; remove an entire development theory on any context-ID/raw-ordered/normalized-multiset/normalized-set match.',
        'protection_scope': 'All raw theories in the designated train and test source files, including theories with no retained QDep questions.',
        'retained_question_ids': question_ids,
        'retained_question_ids_sha256': json_hash(question_ids),
        'removed_question_ids': removed_ids,
        'removed_question_ids_sha256': json_hash(removed_ids),
        'retained_theories': kept,
        'retained_theories_sha256': json_hash(kept),
        'removed_theories': removed,
        'removed_theories_sha256': json_hash(removed),
        'raw_development_theory_count': len(dev_theories),
        'candidate_development_theory_count': sum(bool(t['selected_question_ids']) for t in dev_theories),
        'retained_theory_count': len(kept), 'removed_theory_count': len(removed),
        'removed_question_count': len(removed_ids),
        'removed_theory_counts_by_reason': dict(Counter(reason for theory in removed for reason in theory['reasons'])),
        'removed_question_counts_by_reason': dict(Counter({reason: sum(len(t['selected_question_ids']) for t in removed if reason in t['reasons']) for reason in {r for t in removed for r in t['reasons']}})),
        'removed_questions_by_depth': dict(Counter(str(row['record']['depth']) for row in dev_before if row['theory_key'] not in kept_keys)),
    }
    checks = {
        'historical_train_test_fingerprints_match': all(historical.values()),
        'train_test_counts_unchanged': len(train) == 63796 and len(test) == 44091,
        'train_test_no_context_overlap': all(after['train__test'][key]['unique_shared_keys'] == 0 for key in CONTEXT_KEYS),
        'all_primary_cross_split_context_and_input_overlaps_zero': all(item['unique_shared_keys'] == 0 for pair in after.values() for item in pair.values()),
        'unique_primary_question_ids': all(summaries[name]['duplicate_ids'] == 0 for name in ('train', 'dev_deep', 'test')),
        'development_theory_contexts_unique': all(len({t[key] for t in kept}) == len(kept) for key in CONTEXT_KEYS),
        'development_has_qdep_3_4_5_only': set(summaries['dev_deep']['by_depth']) == {'3', '4', '5'},
        'whole_development_theories_kept_or_removed': len(dev) + len(removed_ids) == len(dev_before),
        'no_retained_development_context_in_any_source_train_test_theory': all(theory_overlap(kept, protected)[key]['unique_shared_keys'] == 0 for protected in (train_theories, test_theories) for key in CONTEXT_KEYS),
    }
    return {
        'root': str(root), 'splits': summaries, 'overlaps_before': before, 'overlaps_after': after,
        'all_raw_source_theory_overlaps': {
            'train__test': theory_overlap(train_theories, test_theories),
            'train__dev_before': theory_overlap(train_theories, dev_theories),
            'dev_before__test': theory_overlap(dev_theories, test_theories),
        },
        'old_fingerprint_matches': historical, 'files': file_meta,
        'dev_selection': selection, 'gate_checks': checks, 'gate_passed': all(checks.values()),
        'normalization': 'Raw model inputs are unchanged. Audit-only normalization casefolds, removes terminal .!?, collapses whitespace, and sorts sentence multiset or set. Context hashes omit query, labels and IDs; context ID is independently checked. Sentence extraction is identical to the raw loader.',
        'read_only': True,
        'primary_protocol': {
            'train_directories': [1, 2], 'train_qdeps': [1, 2],
            'dev_directories': [3, 5], 'dev_qdeps': [3, 4, 5],
            'test_directories': [1, 2, 3, 5], 'test_qdeps': [1, 2, 3, 4, 5],
            'train_test_population_changes': False, 'dev_deduplication_unit': 'whole theory/context',
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = build_audit(args.root.resolve())
    text = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
        print(json.dumps({'gate_passed': result['gate_passed'], 'gate_checks': result['gate_checks'], 'splits': result['splits'], 'removed_theory_count': result['dev_selection']['removed_theory_count'], 'output': str(args.output)}, indent=2))
    else:
        print(text, end='')
    raise SystemExit(0 if result['gate_passed'] else 2)


if __name__ == '__main__':
    main()
