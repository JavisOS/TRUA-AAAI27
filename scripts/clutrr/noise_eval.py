import argparse
import gc
import gzip
import hashlib
import json
import statistics
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from trua.adapters.entity_path.collator import EntityPathCollator
from trua.adapters.entity_path.model import EntityPathTRUA
from trua.baselines import ControlledEntityPathBaseline
from trua.datasets.clutrr.entity_path import CLUTRREntityPathDataset
from trua.encoders import build_tokenizer
from trua.analysis.evaluate import construct
from trua.analysis.runtime import write_json
from trua.training.robustness import _query_inputs
from trua.experiments.annotation_subsets import identity

TYPES=('clean','supporting','irrelevant','disconnected')
MODELS=('trua','content_matched','vanilla')
SEEDS=(0,1,42)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(4*1024*1024),b''):h.update(c)
    return h.hexdigest()

def datasets(tokenizer, noise_root):
    ds={name:CLUTRREntityPathDataset(str(noise_root),name,'test',100,tokenizer=tokenizer,augment=False)
        for name in TYPES}
    for name,d in ds.items():
        assert d.stats['raw_total']>0
        assert d.stats['dropped_total']==0,(name,'Incompatible official rows',d.stats)
        assert len({identity(r) for r in d.data})==len(d)
    return ds

def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = build_tokenizer('deberta-v3', model_name_or_path=args.model)
    data = datasets(tokenizer, args.noise_root)
    collator = EntityPathCollator(tokenizer, model_type='deberta-v3')
    for method in MODELS:
        for seed in SEEDS:
            checkpoint = args.run_root / f'clutrr_deberta_{method}_seed{seed}' / 'selected.pt'
            if not checkpoint.is_file():
                raise FileNotFoundError(f'Missing selected checkpoint: {checkpoint}. See README.md.')
    if args.preflight:
        checks=[]
        for method in MODELS:
            for seed in SEEDS:
                path=args.run_root/f'clutrr_deberta_{method}_seed{seed}/selected.pt'
                payload=torch.load(path,map_location='cpu',weights_only=False);a=payload['args']
                assert a['dataset']=='data_089907f8' and a['external_validation_dataset']=='data_db9b8f04'
                assert a['validation_selection_metric']=='unseen_4_10' and a['seed']==seed
                if method!='vanilla':assert a['lambda_transition']==a['lambda_edge']==1
                checks.append({'method':method,'seed':seed,'checkpoint':str(path),'sha256':sha(path),
                               'kind':payload['kind'],'selected_epoch':payload['selected_epoch'],'args':a,
                               'split_records':payload['split_records']})
                del payload;gc.collect()
        for d in data.values():
            for _ in DataLoader(d,batch_size=32,collate_fn=collator):pass
        write_json(out/'input_check.json',{'passed':True,'populations':{k:d.stats for k,d in data.items()},'checkpoints':checks})
        return
    assert not (out/'metrics.json').exists(),'Refuse overwrite'
    results=[]
    device=torch.device('cuda')
    for method in MODELS:
        for seed in SEEDS:
            path=args.run_root/f'clutrr_deberta_{method}_seed{seed}/selected.pt'
            payload=torch.load(path,map_location='cpu',weights_only=False)
            cfg = payload['args']
            assert cfg['dataset'] == 'data_089907f8' and cfg['external_validation_dataset'] == 'data_db9b8f04'
            assert cfg['validation_selection_metric'] == 'unseen_4_10' and cfg['seed'] == seed
            if method != 'vanilla':
                assert cfg['lambda_transition'] == cfg['lambda_edge'] == 1
            cls=EntityPathTRUA if payload['kind']=='entity_trua' else ControlledEntityPathBaseline
            model=construct(cls,payload['args'],device=device,tokenizer=tokenizer, model_name_or_path=args.model).to(device)
            model.load_state_dict(payload['state_dict'],strict=True);model.eval()
            epoch=payload['selected_epoch'];del payload
            row={'method':method,'seed':seed,'selected_epoch':epoch,'checkpoint':str(path),'types':{}}
            with torch.no_grad(),gzip.open(out/f'{method}_seed{seed}.jsonl.gz','wt') as f:
                for name,d in data.items():
                    correct=[]
                    for raw in DataLoader(d,batch_size=32,collate_fn=collator):
                        batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in raw.items()}
                        logits,_,_=model.compute_logits(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],
                            entity_spans=batch['entity_spans'],query_indices=batch['query_indices'],**_query_inputs(batch))
                        for item,pred in zip(raw['raw_batch'],logits.argmax(-1).tolist()):
                            rec={'id':identity(item),'type':name,'length':item['hops'],'label':item['target_id'],
                                 'prediction':pred,'correct':int(pred==item['target_id'])}
                            f.write(json.dumps(rec)+'\n');correct.append(rec)
                    def summary(items):return {'n':len(items),'correct':sum(r['correct'] for r in items),
                                               'accuracy':sum(r['correct'] for r in items)/len(items)}
                    row['types'][name]={'pooled':summary(correct),
                        **{str(k):summary([r for r in correct if r['length']==k]) for k in (2,3)}}
                    row['types'][name]['macro_2_3']={'accuracy':statistics.mean(row['types'][name][str(k)]['accuracy'] for k in (2,3))}
            for name in TYPES:
                for k in ('pooled','2','3','macro_2_3'):
                    row['types'][name][k]['drop_from_clean_pp']=100*(row['types']['clean'][k]['accuracy']-row['types'][name][k]['accuracy'])
            results.append(row);write_json(out/'partial_results.json',results)
            del model;gc.collect();torch.cuda.empty_cache()
    aggregate={};paired={}
    for name in TYPES:
        aggregate[name]={};paired[name]={}
        for k in ('pooled','2','3','macro_2_3'):
            aggregate[name][k]={}
            for method in MODELS:
                rows=[r['types'][name][k] for r in results if r['method']==method]
                aggregate[name][k][method]={f:{'mean':statistics.mean(r[f] for r in rows),'sd':statistics.stdev(r[f] for r in rows)}
                                            for f in ('accuracy','drop_from_clean_pp')}
            paired[name][k]={}
            for control in MODELS[1:]:
                diffs=[100*(next(r for r in results if r['method']=='trua' and r['seed']==seed)['types'][name][k]['accuracy']-
                            next(r for r in results if r['method']==control and r['seed']==seed)['types'][name][k]['accuracy']) for seed in SEEDS]
                paired[name][k][control]={'seed_order':SEEDS,'difference_pp':diffs,'mean_pp':statistics.mean(diffs),'sd_pp':statistics.stdev(diffs)}
    write_json(out/'metrics.json',{'per_seed':results,'mean_sd':aggregate,'paired_differences':paired,
        'population_note':'Clean/noise are independent released populations; differences are not paired counterfactual drops.'})
    write_json(out/'complete.json',{'complete':True})

if __name__=='__main__':
    p = argparse.ArgumentParser(description='Evaluate selected CLUTRR checkpoints on four released noise populations.')
    p.add_argument('--noise-root', type=Path, required=True)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', default='microsoft/deberta-v3-base')
    p.add_argument('--preflight', action='store_true')
    run(p.parse_args())
