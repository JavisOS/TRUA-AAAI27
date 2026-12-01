"""Frozen 2x2 CLUTRR experiment using unmodified historical model cores."""
import argparse
import gzip
import hashlib
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from trua.clutrr_compat.data.trua_dataset import TruaClutrrDataset
from trua.clutrr_compat.data.trua_collator import TruaBatchCollator
from trua.clutrr_compat.models.backbones import build_tokenizer
from trua.clutrr_compat.models.controlled_unit_baselines import ControlledClutrrBaseline
from trua.clutrr_compat.models.trua_model import TruaReasonerModel
from trua.clutrr_compat.utils.seed import set_seed

DEFAULT_PROTOCOL = Path(__file__).resolve().parents[2] / 'configs/entity_path/core_supervision.json'
DEFAULT_MODEL = 'microsoft/deberta-v3-base'
GROUPS = {'A': ('trua', 1), 'B': ('dat', 0), 'C': ('dat', 1), 'D': ('trua', 0)}

def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))
    tmp.replace(path)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def config(group, seed, model_name):
    core, weight = GROUPS[group]
    return dict(group=group, seed=seed, core=core, lambda_trans=weight, lambda_edge=weight,
        model_name=model_name, epochs=10, batch_size=16, eval_batch_size=32, lr=2e-5,
        optimizer='AdamW', weight_decay=0.01, betas=[0.9, 0.999], eps=1e-8,
        precision='FP32; no AMP', gradient_clipping=None, scheduler=None,
        train_dataset='data_089907f8', train_split='train',
        development_dataset='data_db9b8f04', development_split='test',
        validation_seed=2027, selection='pooled original-view accuracy on official lengths 4-10; earliest on ties',
        seed_data_order=seed+271828, seed_optimization=seed+314159,
        renamed_view_training=True, answer_loss='0.5*CE(original)+0.5*CE(renamed)',
        auxiliary_view='original only, as in original TRUA', lambda_consistency=0,
        pair_features='[subject,object,subject*object]', prediction_head='CLS logits + endpoint MLP logits',
        goal='object' if core=='trua' else 'projected [subject,object,subject*object], injected by original DAT',
        mask='all valid entity pairs including self; no reference edges',
        edge_head='Linear(3H,H),ReLU,Linear(H,21)' if weight else ('unused original TRUA rel_proj' if core=='trua' else None),
        transition_source='TRUA hop_logits' if core=='trua' else 'original DAT _mean_attention_logits; row log_softmax',
        all_checkpoints_retained=True, test_policy='one original-view test inference pass after final checkpoint selection',
        dat_revision='dce218cbf5ec9aa7f90687c1323050a1fba17966')

def datasets(root, model_name, test=False):
    # Called before model construction so the original renamed-view RNG ordering is retained.
    tokenizer = build_tokenizer('deberta-v3', model_name_or_path=model_name)
    if test:
        data = TruaClutrrDataset(str(root), 'data_089907f8', 'test', 100,
                                tokenizer=tokenizer, augment=False)
        assert len(data)==1146 and sum(4<=r['hops']<=10 for r in data.data)==1003
        return tokenizer, data
    train = TruaClutrrDataset(str(root), 'data_089907f8', 'train', 100, tokenizer=tokenizer, augment=True)
    dev = TruaClutrrDataset(str(root), 'data_db9b8f04', 'test', 100, tokenizer=tokenizer,
                           augment=True, augment_seed=2027)
    seen=set(); unique=[]
    for r in dev.data:
        key=(r['story'],tuple(r['query']),r['target_id'])
        if key not in seen:seen.add(key);unique.append(r)
    removed=len(dev.data)-len(unique);dev.data=unique
    assert len(train)==10094 and len(dev)==1045 and removed==3
    assert sum(4<=r['hops']<=10 for r in dev.data)==903
    assert set(r['hops'] for r in train.data)=={2,3}
    assert train.stats['dropped_total']==dev.stats['dropped_total']==0
    return tokenizer, train, dev

def record(data, root):
    def digest(fields):
        h=hashlib.sha256()
        for r in data.data:h.update((json.dumps({k:r.get(k) for k in fields},sort_keys=True)+'\n').encode())
        return h.hexdigest()
    return dict(n=len(data),lengths={str(k):v for k,v in Counter(r['hops'] for r in data.data).items()},
        inputs_sha256=digest(['story','query','target_id','hops','node_spans','path_indices','path_rel_labels']),
        renamed_sha256=digest(['aug_story','aug_query','aug_node_spans']),
        source_files={Path(f).resolve().relative_to(root).as_posix(): sha(f) for f in data.file_names})

def build(group, tokenizer, device, model_name):
    core, supervised=GROUPS[group]
    if core=='trua':
        model=TruaReasonerModel(device,tokenizer,model_type='deberta-v3',model_name_or_path=model_name,
            pooling='cls',prediction_head='cls_pair',consistency_mode='kl',
            use_relation_conditioning=True,use_goal_guidance=True,goal_representation='object',
            use_aggregation_branch=True,use_step_branch=True,edge_supervision_target='separate',
            pair_feature_mode='product',sparse_top_k=0,force_gold_edges=False,use_path_algebra=False)
    else:
        model=ControlledClutrrBaseline(device,tokenizer,core_type='dual_attention',
            model_type='deberta-v3',model_name_or_path=model_name,pooling='cls',pair_feature_mode='product',
            lambda_transition=0,lambda_edge=0)
        if supervised:
            # Added after all original DAT parameters; B and C share identical initial common weights.
            model.edge_classifier=nn.Sequential(nn.Linear(model.hidden_size*3,model.hidden_size),
                                               nn.ReLU(),nn.Linear(model.hidden_size,21))
    return model.to(device)

def move(batch, device):
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items() if k!='raw_batch'}

def forward_view(model,b,aug=False):
    return model.compute_logits(input_ids=b['aug_input_ids' if aug else 'input_ids'],
        attention_mask=b['aug_attention_mask' if aug else 'attention_mask'],
        entity_spans=b['aug_entity_spans' if aug else 'entity_spans'],query_indices=b['query_indices'])

def auxiliary_losses(model, units, edges, b, core):
    scores=edges['hop_logits']; indices=edges['edge_index']
    trans=scores.new_zeros(());edge=scores.new_zeros(());nt=ne=0
    classifier=model.rel_proj if core=='trua' else model.edge_classifier
    for i,path in enumerate(b['path_node_ids']):
        path=path[path>=0]
        if len(path)<2:continue
        src,dst=path[:-1],path[1:]
        matches=indices[i,src]==dst[:,None]
        assert bool(matches.any(-1).all()),'Reference target missing from valid dense row'
        logp=scores[i,src].log_softmax(-1)
        trans=trans-torch.logsumexp(logp.masked_fill(~matches,-1e4),dim=-1).sum();nt+=len(src)
        rels=b['path_rel_ids'][i];rels=rels[rels>=0]
        assert len(rels)==len(src),'Require the identical complete edge target sequence'
        pair=model._pair_features(units[i,src],units[i,dst])
        edge=edge+nn.functional.cross_entropy(classifier(pair),rels,reduction='sum');ne+=len(src)
    return trans/max(nt,1),edge/max(ne,1)

def losses(model,b,group):
    core,weight=GROUPS[group]
    logits,units,edges=forward_view(model,b)
    renamed,_,_=forward_view(model,b,True)
    answer=(nn.functional.cross_entropy(logits,b['labels'])+nn.functional.cross_entropy(renamed,b['labels']))/2
    trans=edge=answer.new_zeros(())
    if weight:trans,edge=auxiliary_losses(model,units,edges,b,core)
    return answer+weight*(trans+edge),dict(answer=answer,transition=trans,edge=edge)

def evaluate(model,loader,device,prediction_path=None):
    model.eval(); rows=[]
    with torch.no_grad():
        for raw in loader:
            b=move(raw,device);logits,_,edges=forward_view(model,b)
            chosen=edges['hop_logits'].masked_fill(~edges['edge_valid'],-1e4).argmax(-1,keepdim=True)
            dest=edges['edge_index'].gather(2,chosen).squeeze(-1)
            for i,r in enumerate(raw['raw_batch']):
                path=r['path_indices'];hits=sum(int(dest[i,src])==dst for src,dst in zip(path,path[1:]))
                rows.append(dict(id=hashlib.sha256(json.dumps([r['story'],r['query'],r['target_id']]).encode()).hexdigest(),
                    official_length=r['hops'],label=r['target_id'],prediction=int(logits[i].argmax()),
                    correct=int(int(logits[i].argmax())==r['target_id']),transition_hits=hits,
                    transition_total=len(path)-1))
    def stats(rr):
        n=len(rr);correct=sum(r['correct'] for r in rr);h=sum(r['transition_hits'] for r in rr);t=sum(r['transition_total'] for r in rr)
        return dict(n=n,correct=correct,accuracy=correct/n,transition_hits=h,transition_total=t,transition_at_1=h/t)
    out={'overall':stats(rows),'heldout_4_10':stats([r for r in rows if 4<=r['official_length']<=10]),
         'per_length':{str(k):stats([r for r in rows if r['official_length']==k]) for k in sorted({r['official_length'] for r in rows})}}
    if prediction_path:
        with gzip.open(prediction_path,'wt') as f:
            for row in rows:f.write(json.dumps(row)+'\n')
    return out

def progress(out,state,**kwargs):
    r=dict(state=state,time=time.time(),pid=os.getpid(),**kwargs);write(out/'progress.json',r);print(json.dumps(r),flush=True)

def verify_record(name, actual, expected):
    if actual != expected:
        fields = sorted(key for key in expected if actual.get(key) != expected[key])
        raise ValueError(f'{name} split does not match the paper protocol ({", ".join(fields)}). '
                         'Check the CLUTRR release and selected tokenizer.')


def run(group, seed, root, model_name, out, protocol_path):
    protocol = json.loads(protocol_path.read_text())
    cfg = config(group, seed, model_name)
    frozen = protocol['runs'][f'{group}_seed{seed}']
    if {key: cfg[key] for key in frozen} != frozen:
        raise ValueError('Run settings differ from the 2x2 experiment protocol.')
    set_seed(seed)
    tokenizer, train, dev = datasets(root, model_name)
    splits = dict(train=record(train, root), development=record(dev, root))
    expected = protocol['splits'][str(seed)]
    for name, actual in splits.items():
        verify_record(name, actual, expected[name])

    out.mkdir(parents=True, exist_ok=False)
    (out / 'checkpoints').mkdir()
    write(out / 'config.json', cfg)
    write(out / 'splits.json', splits)
    collator=TruaBatchCollator(tokenizer,model_type='deberta-v3');g=torch.Generator().manual_seed(seed+271828)
    train_loader=DataLoader(train,batch_size=16,shuffle=True,collate_fn=collator,generator=g,num_workers=0)
    dev_loader=DataLoader(dev,batch_size=32,shuffle=False,collate_fn=collator,num_workers=0)
    device=torch.device('cuda');model=build(group,tokenizer,device,model_name)
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    torch.manual_seed(seed+314159);torch.cuda.manual_seed_all(seed+314159)
    started=time.time();history=[];best_correct=-1;best_epoch=None
    for epoch in range(1,11):
        model.train();sums=Counter()
        for step,raw in enumerate(train_loader,1):
            optimizer.zero_grad(set_to_none=True);loss,parts=losses(model,move(raw,device),group)
            assert bool(torch.isfinite(loss)), 'Nonfinite loss'
            loss.backward();optimizer.step()
            for k,v in parts.items():sums[k]+=float(v.detach())
            if step in [1,10] or step%100==0:progress(out,'training',epoch=epoch,step=step,steps_per_epoch=len(train_loader),elapsed_seconds=time.time()-started,loss=float(loss.detach()))
        dev_metrics=evaluate(model,dev_loader,device)
        correct=dev_metrics['heldout_4_10']['correct']
        if correct>best_correct:best_correct=correct;best_epoch=epoch
        history.append(dict(epoch=epoch,train_losses={k:v/step for k,v in sums.items()},development=dev_metrics))
        write(out/'validation_history.json',history)
        target=out/'checkpoints'/f'epoch_{epoch}.pt';tmp=target.with_suffix('.tmp')
        torch.save(dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
            optimizer=optimizer.state_dict(),epoch=epoch,config=cfg,split_records=splits,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
            python_rng=random.getstate(),numpy_rng=np.random.get_state(),data_order_rng=g.get_state()),tmp);tmp.replace(target)
        write(out/'selection.json',dict(epoch=best_epoch,correct=best_correct,total=903,accuracy=best_correct/903))
        progress(out,'epoch_complete',epoch=epoch,selected_epoch=best_epoch,elapsed_seconds=time.time()-started)
    # Test data are first constructed only after completing checkpoint selection.
    payload=torch.load(out/'checkpoints'/f'epoch_{best_epoch}.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(payload['state_dict'],strict=True);del payload
    _, test = datasets(root, model_name, test=True)
    splits['test'] = record(test, root)
    verify_record('test', splits['test'], expected['test'])
    write(out / 'splits.json', splits)
    progress(out,'final_test',selected_epoch=best_epoch)
    result=evaluate(model,DataLoader(test,batch_size=32,collate_fn=collator),device,out/'predictions.jsonl.gz')
    assert result['heldout_4_10']['n']==1003 and result['overall']['n']==1146
    write(out/'metrics.json',dict(config=cfg,selected_epoch=best_epoch,test=result,elapsed_seconds=time.time()-started,
        test_inference_passes=1,all_seeds_reported=True,checkpoint_count=10))
    write(out/'complete.json',dict(complete=True,group=group,seed=seed,checkpoint_count=10));progress(out,'complete')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=GROUPS, required=True)
    parser.add_argument('--seed', type=int, choices=(0, 1, 42), required=True)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    root = args.data_root.resolve()
    for split in ('data_089907f8', 'data_db9b8f04'):
        if not (root / split).is_dir():
            parser.error(f'Missing {root / split}. See docs/DATA.md.')
    if args.out.exists():
        parser.error(f'Output directory already exists: {args.out}')
    run(args.group, args.seed, root, args.model, args.out, args.protocol)


if __name__ == '__main__':
    main()
