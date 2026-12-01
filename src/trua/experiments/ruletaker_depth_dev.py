"""RuleTaker with a single, frozen held-out-depth development selector.

Development uses depth-3/depth-5 files, filtered to QDep3..5 and deduplicated
at the theory level. Rank by pooled answer accuracy, then Evidence@1, then
retain the earliest epoch. Test is evaluated once, after selection.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import transformers
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from trua.adapters.proposition_evidence.pipeline import (
    PropositionEvidenceTRUA, TextEvidenceDataset, evidence_ce_loss, evaluate,
    move, split_record,
)
from trua.datasets.ruletaker import load_ruletaker_raw
from trua.analysis.runtime import write_json
from trua.experiments.annotation_subsets import shallow_diagnostic_data, evaluate_without_rng_effect

LABELS = ('false', 'true')
SELECTORS = ('deep_micro',)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def record(args, state, **kw):
    row = {'state': state, 'pid': os.getpid(), 'time': time.time(), **kw}
    write_json(args.out/'progress.json', row)
    print(json.dumps(row), flush=True)

def load_samples(root, dirs, split, depths):
    rows = load_ruletaker_raw(root, dirs, split, None, depths)
    extra = {}
    for d in dirs:
        source = root/f'depth-{d}'/f'meta-{split}.jsonl'
        for line in source.open():
            c = json.loads(line)
            for qid, q in c['questions'].items():
                if int(q.get('QDep', c.get('maxD', -1))) not in depths:
                    continue
                ident = f"{c['id']}_{qid}"
                if ident in extra: raise ValueError('Duplicate ID: '+ident)
                extra[ident] = {'context_id': c['id'], 'question_id': qid,
                                'strategy': q.get('strategy', 'unspecified'),
                                'source_file': str(source)}
    assert len(rows) == len(extra)
    for row in rows: row.update(extra[row['id']])
    return rows

def canonical_context(row):
    # Query-independent: catches a shared theory even with a different question.
    norm = lambda text: ' '.join(text.casefold().strip().rstrip('.!?').split())
    return tuple(sorted(set(norm(text) for text in row['sentences'])))

def load_data(args):
    audit = json.loads(args.data_audit.read_text())
    assert audit['gate_passed'], 'Independent theory-level data audit failed'
    dev_before = load_samples(args.root, [3,5], 'dev', [3,4,5])
    retained = audit['dev_selection']['retained_question_ids']
    assert len(retained) == len(set(retained)), 'Duplicate retained development IDs'
    retained_set = set(retained)
    dev = [row for row in dev_before if row['id'] in retained_set]
    assert [row['id'] for row in dev] == retained, 'Development membership/order mismatch'
    before_record = split_record(dev_before)
    before_expected = audit['splits']['dev_deep_before']
    assert before_record['examples'] == before_expected['n']
    assert before_record['sha256'] == before_expected['fingerprints']['evidence_labels']
    data = {'train': load_samples(args.root, [1,2], 'train', [1,2]),
            'dev': dev,
            'test': load_samples(args.root, [1,2,3,5], 'test', [1,2,3,4,5])}
    assert len(data['train']) == 63796 and len(data['test']) == 44091
    expected_depths = {'train':{1,2}, 'dev':{3,4,5}, 'test':{1,2,3,4,5}}
    assert all(set(r['depth'] for r in data[k]) == expected_depths[k] for k in data)
    for a,b in [('train','dev'),('train','test'),('dev','test')]:
        assert not ({r['id'] for r in data[a]} & {r['id'] for r in data[b]}), (a,b,'ID overlap')
        assert not ({r['context_id'] for r in data[a]} & {r['context_id'] for r in data[b]}), (a,b,'theory ID overlap')
        assert not ({canonical_context(r) for r in data[a]} & {canonical_context(r) for r in data[b]}), (a,b,'theory content overlap')
    return data

def scores(metrics):
    # All dev questions have QDep3..5. Pool questions, not depth means.
    assert set(metrics['by_depth_counts']) == {'3','4','5'}
    return {'deep_micro': float(metrics['accuracy'])}

def selection_key(metrics):
    evidence = metrics['evidence_at_1']
    return float(metrics['accuracy']), 0.0 if evidence is None else float(evidence)

def improved_selectors(best, current, metrics):
    # Strict lexicographic comparison retains the earliest epoch on a full tie.
    key = selection_key(metrics)
    return [k for k in SELECTORS if key > (best[k]['score'], best[k]['evidence_tiebreak'])]

def verify_audit(audit, data, root):
    assert audit['gate_passed'], 'Theory-level audit did not pass'
    assert Path(audit['root']) == root, 'Audit used a different source root'
    assert all(audit['old_fingerprint_matches'].values()), 'Historical population mismatch'
    names = {'train':'train', 'dev':'dev_deep', 'test':'test'}
    for name, audit_name in names.items():
        expected = audit['splits'][audit_name]
        assert expected['duplicate_ids'] == 0
        actual = split_record(data[name])
        assert actual['examples'] == expected['n']
        assert actual['sha256'] == expected['fingerprints']['evidence_labels'], (name,'fingerprint mismatch')
    for key in ('train__dev_deep','train__test','dev_deep__test'):
        for kind in ('id','ordered','canonical','context_id','context_raw_ordered','context_norm_multiset','context_norm_set'):
            assert audit['overlaps_after'][key][kind]['unique_shared_keys'] == 0, (key,kind,'overlap')

def reference_evidence_hit(row, top):
    # Match evaluate(): undefined for encoders or rows with no reference support.
    if top is None or not any(row['evidence_labels']):
        return None
    assert 0 <= top < len(row['evidence_labels'])
    return int(row['evidence_labels'][top] > 0)

def diagnostics(metrics):
    counts = [sum(row[i] for row in metrics['confusion_matrix']) for i in range(2)]
    return {'predicted_label_counts': dict(zip(LABELS, counts)),
            'single_label_prediction': sum(x>0 for x in counts) == 1}

def dataset_loader(rows, tokenizer, args, training=False):
    ds = TextEvidenceDataset(rows, tokenizer, 32, 512, False)
    g = torch.Generator().manual_seed(args.seed+271828) if training else None
    return DataLoader(ds, batch_size=16, shuffle=training, collate_fn=ds.collate, generator=g)

def selected_test(model, rows, loader, device, out):
    predictions = []; offset = 0; model.eval()
    with torch.no_grad(), gzip.open(out, 'wt') as f:
        for batch in loader:
            moved = move(batch, device); logits, attention = model(moved)
            probs = logits.softmax(-1).tolist(); preds = logits.argmax(-1).tolist()
            evidence_top = attention.masked_fill(~moved['mask'], -1e4).argmax(-1).tolist() if attention is not None else [None]*len(preds)
            for i, (pred, prob, top) in enumerate(zip(preds, probs, evidence_top)):
                row = rows[offset+i]
                rec = {k:row[k] for k in ('id','context_id','question_id','strategy','source_file','depth','label')}
                rec.update(prediction=pred, probabilities=prob, correct=int(pred==row['label']),
                           evidence_at_1=reference_evidence_hit(row, top),
                           input_sha256=hashlib.sha256((row['context']+'\n'+row['query']).encode()).hexdigest())
                predictions.append(rec); f.write(json.dumps(rec)+'\n')
            offset += len(preds)
    assert offset == len(rows)
    def summary(items):
        confusion = [[sum(r['label']==y and r['prediction']==p for r in items) for p in (0,1)] for y in (0,1)]
        evidence=[r['evidence_at_1'] for r in items if r['evidence_at_1'] is not None]
        return {'n':len(items),'correct':sum(r['correct'] for r in items),
                'accuracy':sum(r['correct'] for r in items)/len(items),'confusion_matrix':confusion,
                'evidence_at_1':sum(evidence)/len(evidence) if evidence else None,
                'evidence_total':len(evidence)}
    result = {'overall':summary(predictions), 'heldout_3_5':summary([r for r in predictions if r['depth']>=3]),
              'seen_1_2':summary([r for r in predictions if r['depth']<=2])}
    for field in ('depth','label','strategy'):
        groups = defaultdict(list)
        for row in predictions: groups[str(row[field])].append(row)
        result['by_'+field] = {k:summary(v) for k,v in sorted(groups.items())}
    result['by_depth_label']={f'{d}/{label}':summary([r for r in predictions if r['depth']==d and r['label']==label])
                              for d in range(1,6) for label in (0,1)}
    return result

def run(args):
    args.root = args.root.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out/'complete.json').exists(): raise RuntimeError('Completed run exists; refusing overwrite')
    if (args.out/'validation_history.json').exists(): raise RuntimeError('Partial run exists; explicit recovery needed; refusing silent restart')
    if not args.data_audit.is_file(): raise RuntimeError('Independent data audit is required before preflight or training')
    data = load_data(args)
    verify_audit(json.loads(args.data_audit.read_text()), data, args.root)
    config = {'dataset':'ruletaker_raw', 'core':args.core, 'use_query_anchor':args.core!='encoder', 'answer_head':'unchanged PropositionEvidenceTRUA', 'auxiliary_dev_rng':'QDep1-2 diagnostic pass saves/restores RNG' if args.core=='self_attention' else None, 'seed':args.seed, 'epochs':10,
              'batch_size':16, 'lr':2e-5, 'weight_decay':1e-4, 'model_name':args.model,
              'lambda_evidence':1.0 if args.core in ('trua','self_attention') else 0.0,
              'train_dirs':[1,2], 'train_qdep':[1,2], 'dev_dirs':[3,5], 'dev_qdep':[3,4,5],
              'test_dirs':[1,2,3,5], 'test_qdep':[1,2,3,4,5], 'primary_selector':'deep_micro',
              'auxiliary_selectors':[], 'tie_rule':'pooled answer accuracy, then Evidence@1 (undefined maps to 0), then earliest epoch',
              'depth_validation_scope':'target-depth development labels are used; not depth-unseen model selection',
              'test_selection':'none; exactly one final selected checkpoint evaluation',
              'validation_rng':'original RuleTaker runtime semantics: evaluate directly; no RNG isolation',
              'historical_protocol_difference':'only held-out-depth development population and theory-level auditing change; original Evidence@1 tie-break and validation RNG semantics retained',
              'context_deduplication':'whole development theories, independent of question; remove train/test overlaps and duplicate development contexts',
              'randomness':{'initialization':args.seed,'data_order':args.seed+271828,'optimization':args.seed+314159},
              'max_sentences':32,'max_tokens':512,'allow_truncation':False,'precision':'float32; no AMP',
              'gradient_clipping':None,'learning_rate_scheduler':None,
              'runner_sha256':sha(__file__),
              'independent_data_audit_sha256':sha(args.data_audit),
              'software':{'python':platform.python_version(),'torch':torch.__version__,'transformers':transformers.__version__}}
    write_json(args.out/'config.json',config)
    split_records={k:split_record(v) for k,v in data.items()}; write_json(args.out/'splits.json',split_records)
    if args.preflight:
        tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=args.local_files_only)
        for rows in data.values():
            # Exact full-input guard is active on every actual batch; representative collations checked here.
            dataset_loader(rows[:16],tokenizer,args).dataset.collate([TextEvidenceDataset(rows[:16],tokenizer,32,512,False)[i] for i in range(16)])
        record(args,'preflight_passed',split_records=split_records); return
    is_content = args.core == 'self_attention'
    diagnostic_rows = shallow_diagnostic_data(args, data) if is_content else None
    device=torch.device('cuda'); random.seed(args.seed); torch.manual_seed(args.seed)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=args.local_files_only)
    is_trua=args.core=='trua'; has_query=args.core!='encoder'
    supervised_core=args.core in ('trua','self_attention')
    diagnostic_loader=dataset_loader(diagnostic_rows,tokenizer,args) if is_content else None
    model=PropositionEvidenceTRUA(args.model,freeze_encoder=False,relation_channels=8,
           use_relation_conditioning=is_trua,use_goal_guidance=has_query and not is_content,use_query_anchor=has_query,
           use_aggregation_branch=is_trua,use_step_branch=is_trua,core_type=args.core,num_labels=2,
           local_files_only=args.local_files_only).to(device)
    loaders={k:dataset_loader(v,tokenizer,args,k=='train') for k,v in data.items()}
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5,weight_decay=1e-4)
    torch.manual_seed(args.seed+314159); torch.cuda.manual_seed_all(args.seed+314159)
    torch.cuda.reset_peak_memory_stats(); start=time.monotonic(); history=[]; best={k:{'score':-1.0,'evidence_tiebreak':-1.0,'epoch':None} for k in SELECTORS}
    checkpoint_dir=args.out/'checkpoints'; checkpoint_dir.mkdir(exist_ok=True)
    write_json(args.out/'model.json',{'parameters':sum(p.numel() for p in model.parameters()),'device':str(device)})
    for epoch in range(1,11):
        model.train(); losses=[]; answer_losses=[]; auxiliary_losses=[]; train_counts=Counter(); grad_stats=[]; train_correct=0
        for step,batch in enumerate(loaders['train'],1):
            b=move(batch,device); logits,attention=model(b)
            answer_loss=nn.functional.cross_entropy(logits,b['label']);loss=answer_loss
            auxiliary_loss=evidence_ce_loss(attention,b['mask'],b['evidence']) if supervised_core else None
            if auxiliary_loss is not None: loss=loss+auxiliary_loss
            optimizer.zero_grad(); loss.backward()
            if step==1 or step%100==0:
                grad=float(torch.linalg.vector_norm(torch.stack([p.grad.detach().norm() for p in model.parameters() if p.grad is not None])))
                if not math.isfinite(grad): raise RuntimeError('Nonfinite gradient')
                grad_stats.append(grad)
            optimizer.step(); val=float(loss.detach())
            if not math.isfinite(val): raise RuntimeError('Nonfinite loss')
            losses.append(val);answer_losses.append(float(answer_loss.detach()))
            auxiliary_losses.append(float(auxiliary_loss.detach()) if auxiliary_loss is not None else 0.0)
            train_counts.update(logits.detach().argmax(-1).tolist())
            train_correct+=int((logits.detach().argmax(-1)==b['label']).sum())
            if step in (1,10) or step%100==0:
                record(args,'training',epoch=epoch,step=step,steps_per_epoch=len(loaders['train']),loss=val,
                       elapsed_seconds=time.monotonic()-start,gradient_norm_latest=grad_stats[-1])
        metrics=evaluate(model,loaders['dev'],device,LABELS)
        shallow = evaluate_without_rng_effect(model, diagnostic_loader, device, LABELS) if is_content else None
        selector_scores=scores(metrics)
        history.append({'epoch':epoch,'train_loss':sum(losses)/len(losses),'train_predicted_labels':dict(train_counts),
                        'train_answer_loss':sum(answer_losses)/len(answer_losses),
                        'train_auxiliary_loss':sum(auxiliary_losses)/len(auxiliary_losses),
                        'online_train_accuracy':train_correct/len(data['train']),
                        'sampled_grad_norm_min':min(grad_stats),'sampled_grad_norm_max':max(grad_stats),
                        'dev':metrics,'dev_diagnostics':diagnostics(metrics),'selector_scores':selector_scores})
        if shallow is not None:
            history[-1].update(dev_qdep_1_5_accuracy={**shallow['by_depth'], **metrics['by_depth']},
                               dev_qdep_1_5_counts={**shallow['by_depth_counts'], **metrics['by_depth_counts']},
                               shallow_dev=shallow)
        write_json(args.out/'validation_history.json',history)
        improved=improved_selectors(best,selector_scores,metrics)
        target = checkpoint_dir / f'epoch_{epoch}.pt'
        if is_content or improved:
            temp = target.with_suffix('.tmp')
            assert not target.exists()
            payload = {'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                       'config':config,'epoch':epoch,'split_records':split_records}
            if is_content:
                payload.update(optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                               cuda_rng=torch.cuda.get_rng_state_all(), random_state=random.getstate(),
                               data_order_rng=loaders['train'].generator.get_state())
            torch.save(payload, temp)
            temp.replace(target)
        if improved:
            for k in improved: best[k]={'score':selector_scores[k],'evidence_tiebreak':selection_key(metrics)[1],
                                     'evidence_at_1':metrics['evidence_at_1'],'epoch':epoch,'checkpoint':str(target)}
        write_json(args.out/'selections.json',best)
        record(args,'epoch_complete',epoch=epoch,selectors=best,dev=metrics['accuracy'],elapsed_seconds=time.monotonic()-start)
    results={}; unique_epochs=sorted(set(v['epoch'] for v in best.values()))
    assert len(unique_epochs) == 1, 'Only one predeclared selector is permitted'
    for epoch in unique_epochs:
        payload=torch.load(checkpoint_dir/f'epoch_{epoch}.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(payload['state_dict'],strict=True);del payload
        record(args,'selected_checkpoint_test',epoch=epoch,selectors=[k for k in best if best[k]['epoch']==epoch])
        output=args.out/f'test_epoch_{epoch}.jsonl.gz'
        results[str(epoch)]=selected_test(model,data['test'],loaders['test'],device,output)
        results[str(epoch)].update(predictions=str(output),prediction_sha256=sha(output),checkpoint_sha256=sha(checkpoint_dir/f'epoch_{epoch}.pt'))
        write_json(args.out/'test_results_by_epoch.json',results)
    summary={'config':config,'selections':best,'results_by_selector':{k:results[str(v['epoch'])] for k,v in best.items()},
             'test_forward_passes':len(unique_epochs),'elapsed_seconds':time.monotonic()-start,
             'peak_memory_gib':torch.cuda.max_memory_allocated()/2**30,'all_runs_retained_including_single_label_predictions':True}
    write_json(args.out/'metrics.json',summary);write_json(args.out/'complete.json',{'complete':True,'primary':'deep_micro','selections':best})
    record(args,'complete',elapsed_seconds=time.monotonic()-start)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--core',choices=['trua','encoder','dual_attention','self_attention'],required=True)
    p.add_argument('--seed',type=int,choices=[0,1,42],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('data/rule-reasoning-dataset-V2020.2.5.0/original'))
    p.add_argument('--model',default='microsoft/deberta-v3-base')
    p.add_argument('--local-files-only', action='store_true')
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--data-audit',type=Path,required=True, help='Manifest produced by scripts/ruletaker/prepare_depth_dev.py.')
    args=p.parse_args()
    try: run(args)
    except Exception as e:
        if not (args.out/'complete.json').exists():
            args.out.mkdir(parents=True,exist_ok=True)
            record(args,'failed',error=repr(e))
        raise


if __name__ == '__main__':
    main()
