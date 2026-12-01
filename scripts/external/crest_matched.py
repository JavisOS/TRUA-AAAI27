"""Matched-backbone/development CREST-style control; not official CREST."""
import argparse
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from trua.clutrr_compat.crest_views import CrestCLUTRRDataset, CrestCollator
from trua.clutrr_compat.models.text_classifier import BaselineModel
from trua.clutrr_compat.config.relation_schema import RELATION_ID_MAP_21_WITH_NOTHING as REL
from trua.clutrr_compat.models.backbones import build_tokenizer
from trua.clutrr_compat.utils.parsing import parse_pair_literal
from trua.clutrr_compat.utils.seed import set_seed

def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, sort_keys=True))
    temp.replace(path)

def record(row):
    return {'id': row[1], 'story': row[2], 'query': list(parse_pair_literal(row[3])),
            'label': row[5], 'label_id': REL[row[5]], 'hops': int(row[10].rsplit('.', 1)[-1])}

def canonical(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()

def datasets(out, root):
    train = CrestCLUTRRDataset(root, 'data_089907f8', 'train', seed=42)
    dev = CrestCLUTRRDataset(root, 'data_db9b8f04', 'test', seed=2027)
    test = CrestCLUTRRDataset(root, 'data_089907f8', 'test', seed=999)
    unique, seen = [], set()
    for row in dev.data:
        key = (row[2], tuple(parse_pair_literal(row[3])), REL[row[5]])
        if key not in seen:
            seen.add(key)
            unique.append(row)
    removed = len(dev.data) - len(unique)
    dev.data = unique
    records = {name: [record(row) for row in ds.data]
               for name, ds in [('train', train), ('dev', dev), ('test', test)]}
    assert [len(records[x]) for x in ['train','dev','test']] == [10094,1045,1146]
    assert removed == 3
    assert sum(4 <= r['hops'] <= 10 for r in records['dev']) == 903
    assert set(r['hops'] for r in records['train']) == {2,3}
    keys = {name: {(r['story'],tuple(r['query']),r['label']) for r in rows} for name,rows in records.items()}
    assert not (keys['train'] & keys['dev'] or keys['test'] & keys['dev'])
    meta = {'counts': {n: len(r) for n,r in records.items()}, 'removed_dev_duplicates': removed,
            'dev_unseen_4_10_count': 903, 'canonical_hashes': {n:canonical(r) for n,r in records.items()},
            'label_map': REL, 'source_files': {}}
    for name, rows in records.items():
        with gzip.open(out / (name + '_id_labels_inputs.jsonl.gz'), 'wt', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    for folder in ['data_089907f8','data_db9b8f04']:
        for p in sorted((Path(root)/folder).glob('*.csv')):
            meta['source_files'][p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    write(out/'data_manifest.json', meta)
    return train, dev, test, records, meta

def loss_fn(model, batch):
    base = model(batch['base_input_ids'], batch['base_attention_mask'])['logits']
    renamed = model(batch['renamed_input_ids'], batch['renamed_attention_mask'])['logits']
    reversed_logits = model(batch['reverse_input_ids'], batch['reverse_attention_mask'])['logits']
    main = F.cross_entropy(base, batch['labels'])
    rename = F.cross_entropy(renamed, batch['labels'])
    mask = batch['reverse_mask']
    reverse = F.cross_entropy(reversed_logits[mask], batch['reverse_labels'][mask]) if mask.any() else main.new_zeros(())
    consistency = F.kl_div(F.log_softmax(renamed, dim=-1), F.softmax(base.detach(),dim=-1), reduction='batchmean')
    loss = main + 0.5 * (rename + reverse) + 0.5 * consistency
    return loss, dict(main=float(main.detach()), rename=float(rename.detach()), reverse=float(reverse.detach()), consistency=float(consistency.detach()))

@torch.no_grad()
def evaluate(model, loader, records, path=None):
    model.eval()
    rows, offset = [], 0
    for batch in loader:
        logits = model(batch['base_input_ids'], batch['base_attention_mask'])['logits']
        for pred, target, hop in zip(logits.argmax(-1).tolist(),batch['labels'].tolist(),batch['hops'].tolist()):
            source = records[offset]
            assert target == source['label_id'] and hop == source['hops']
            rows.append(dict(id=source['id'], label_id=target, predicted_label_id=pred, hops=hop, correct=pred==target))
            offset += 1
    assert offset == len(records)
    per_hop = {}
    for hop in sorted({r['hops'] for r in rows}):
        subset = [r for r in rows if r['hops']==hop]
        correct = sum(r['correct'] for r in subset)
        per_hop[str(hop)] = dict(total=len(subset),correct=correct,accuracy=correct/len(subset))
    unseen = [r for r in rows if 4 <= r['hops'] <= 10]
    result = dict(overall=sum(r['correct'] for r in rows)/len(rows),
                  unseen_4_10=sum(r['correct'] for r in unseen)/len(unseen),
                  total=len(rows),per_hop=per_hop)
    if path:
        with gzip.open(path, 'wt') as f:
            for row in rows:
                f.write(json.dumps(row)+'\n')
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, choices=(0, 1, 42), required=True)
    ap.add_argument('--data-root', type=Path, default=Path('data'))
    ap.add_argument('--model', default='microsoft/deberta-v3-base')
    ap.add_argument('--out', required=True)
    ap.add_argument('--prepare-only', action='store_true')
    args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():
        raise RuntimeError('Refusing to replace completed run')
    torch.set_num_threads(4)
    train,dev,test,records,data_meta=datasets(out, str(args.data_root))
    config=dict(seed=args.seed,model_type='deberta-v3',model_name_or_path=args.model,
                epochs=10,lr=2e-5,batch_size=16,eval_batch_size=32,cf_weight=1.0,consistency_weight=0.5,
                training_lengths=[2,3],validation_selection_metric='unseen_4_10',validation_fraction=0.0,
                data_order_seed=args.seed+271828,optimization_seed=args.seed+314159,
                counterfactual_data_seed=42,dev_counterfactual_seed=2027,test_counterfactual_seed=999,
                scope='crest_inspired_control_not_official_reproduction',
                selection_rule='highest independent dev unseen_4_10 answer accuracy; earliest epoch on ties',
                final_test_evaluations=1,torch_version=torch.__version__)
    config['source_sha256']={str(p.relative_to(Path(__file__).parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in Path(__file__).parent.rglob('*.py') if '__pycache__' not in str(p)}
    write(out/'config.json',config)
    print(json.dumps({'event':'data_verified','counts':data_meta['counts'],'dev_unseen_count':903}),flush=True)
    if args.prepare_only: return
    assert torch.cuda.is_available(), 'GPU required'
    device=torch.device('cuda:0')
    set_seed(args.seed)
    tokenizer=build_tokenizer(config['model_type'], model_name_or_path=config['model_name_or_path'])
    collator=CrestCollator(tokenizer,device,config['model_type'])
    gen=torch.Generator().manual_seed(config['data_order_seed'])
    loaders={name:DataLoader(ds,batch_size=16 if name=='train' else 32,shuffle=name=='train',
                 collate_fn=collator,num_workers=0,**({'generator':gen} if name=='train' else {}))
             for name,ds in [('train',train),('dev',dev),('test',test)]}
    model=BaselineModel(config['model_type'],len(REL),model_name_or_path=config['model_name_or_path']).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5)
    torch.manual_seed(config['optimization_seed']); torch.cuda.manual_seed_all(config['optimization_seed'])
    torch.cuda.reset_peak_memory_stats()
    start=time.time(); best=-1.; best_epoch=None; history=[]
    for epoch in range(1,11):
        model.train(); totals=collections.Counter()
        for step,batch in enumerate(loaders['train'],1):
            optimizer.zero_grad(set_to_none=True)
            loss,parts=loss_fn(model,batch)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            loss.backward(); optimizer.step()
            totals.update(parts); totals['loss']+=float(loss.detach())
            if step==1 or step%100==0:
                progress=dict(status='training',pid=os.getpid(),seed=args.seed,epoch=epoch,step=step,steps_per_epoch=len(loaders['train']),loss=float(loss.detach()),elapsed_seconds=time.time()-start)
                write(out/'progress.json',progress); print(json.dumps(progress),flush=True)
        val=evaluate(model,loaders['dev'],records['dev'])
        history.append(dict(epoch=epoch,train={k:v/step for k,v in totals.items()},validation=val))
        write(out/'validation_history.json',history)
        score=val['unseen_4_10']
        if score>best:
            best=score; best_epoch=epoch
            torch.save({'model_state_dict':model.state_dict(),'epoch':epoch,'validation':val,'config':config},out/'selected.pt.tmp')
            (out/'selected.pt.tmp').replace(out/'selected.pt')
        print(json.dumps({'event':'epoch_complete','epoch':epoch,'validation':val,'selected_epoch':best_epoch}),flush=True)
    training_seconds=time.time()-start
    state=torch.load(out/'selected.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(state['model_state_dict'])
    teststart=time.time()
    metrics=evaluate(model,loaders['test'],records['test'],out/'test_predictions.jsonl.gz')
    result=dict(configuration=config,data=data_meta,selected_epoch=best_epoch,selected_validation=best,
                validation_history=history,test=metrics,training_seconds=training_seconds,
                test_seconds=time.time()-teststart,peak_memory_gib=torch.cuda.max_memory_allocated()/2**30,
                checkpoint_sha256=hashlib.sha256((out/'selected.pt').read_bytes()).hexdigest())
    write(out/'metrics.json',result)
    write(out/'progress.json',dict(status='complete',seed=args.seed,selected_epoch=best_epoch,test=metrics))
    (out/'complete.json').write_text(json.dumps({'finished_at_unix':time.time(),'status':'complete'}))
    print(json.dumps({'event':'completed','test':metrics}),flush=True)

if __name__=='__main__':
    main()
