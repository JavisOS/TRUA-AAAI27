"""Isolated GFaiR OWA three-class loader/runner; no change to binary loaders."""
import argparse
import gzip
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer
from trua.adapters.proposition_evidence.pipeline import (
    PropositionEvidenceTRUA, TextEvidenceDataset, move, evaluate, evidence_ce_loss, split_record)
from trua.analysis.runtime import write_json
from trua.experiments.ruletaker_depth_dev import dataset_loader, selection_key, sha

LABELS=('false','true','unknown')

def load_gfair_owa3(data_dir, split):
    path = data_dir / f'{split}.prepared.jsonl'
    rows=[json.loads(line) for line in path.open()]
    assert len(rows)=={'train':89918,'dev':13286,'test':25785}[split]
    assert set(r['label'] for r in rows)=={0,1,2}
    assert len(set(r['id'] for r in rows))==len(rows)
    return rows

def progress(args,state,**kw):
    row={'state':state,'pid':os.getpid(),'time':time.time(),**kw}
    write_json(args.out/'progress.json',row);print(json.dumps(row),flush=True)

def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    assert not (args.out/'validation_history.json').exists(),'Refuse overwrite'
    manifest = args.prepared / 'alignment.json'
    audit = json.loads(manifest.read_text())
    assert audit['passed']
    for split in ('train','dev','test'):
        assert sha(args.prepared/f'{split}.prepared.jsonl')==audit[split]['prepared_sha256']
    data={s:load_gfair_owa3(args.prepared,s) for s in ('train','dev','test')}
    records={s:split_record(rows) for s,rows in data.items()}
    config={'dataset':'ruletaker_gfair_owa3','seed':args.seed,'epochs':10,'batch_size':16,
            'lr':2e-5,'weight_decay':1e-4,'lambda_evidence':1.0,'model_name':args.model,
            'core':'trua','query_anchor':True,'relation_channels':8,'num_labels':3,
            'label_mapping':dict(zip(LABELS,range(3))),'selection':'GFaiR dev pooled answer accuracy, then Evidence@1, then earliest',
            'max_sentences':32,'max_tokens':512,'allow_truncation':False,'precision':'float32; no AMP',
            'gradient_clipping':None,'learning_rate_scheduler':None,
            'randomness':{'initialization':args.seed,'data_order':args.seed+271828,'optimization':args.seed+314159},
            'evidence_provenance':audit['evidence_source'],'annotation_audit_sha256':sha(manifest),
            'runner_sha256':sha(__file__),
            'report':['three-class test accuracy','class conditional accuracies and counts','confusion matrix','selected epoch','annotation coverage'],
            'all_checkpoints_retained':True}
    write_json(args.out/'config.json',config);write_json(args.out/'splits.json',records)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=args.local_files_only)
    if args.preflight:
        limits={}
        for split,rows in data.items():
            assert max(len(r['sentences']) for r in rows)<=32
            # Exhaustive token length checks, deduplicated text strings only; no truncation.
            pairs=list({(r['context'],r['query']) for r in rows})
            mx=0
            for i in range(0,len(pairs),256):
                group=pairs[i:i+256]
                encoded=tokenizer([r[0] for r in group],[r[1] for r in group],truncation=False)
                mx=max(mx,max(map(len,encoded['input_ids'])))
            assert mx<=512,(split,mx)
            for texts,limit in [(list({r['query'] for r in rows}),64),(list({s for r in rows for s in r['sentences']}),96)]:
                for i in range(0,len(texts),256):
                    assert max(map(len,tokenizer(texts[i:i+256],truncation=False)['input_ids']))<=limit
            limits[split]={'max_sentences':max(len(r['sentences']) for r in rows),'max_context_query_tokens':mx}
        model=PropositionEvidenceTRUA(args.model,freeze_encoder=False,relation_channels=8,
              use_relation_conditioning=True,use_goal_guidance=True,use_query_anchor=True,
              use_aggregation_branch=True,use_step_branch=True,core_type='trua',num_labels=3,local_files_only=args.local_files_only)
        batch=next(iter(dataset_loader(data['dev'][:2],tokenizer,args)))
        model.eval()
        with torch.no_grad():logits,scores=model(batch)
        assert logits.shape==(2,3) and scores.shape==batch['mask'].shape
        write_json(args.out/'input_check.json',{'passed':True,'limits':limits,'splits':records,'output_shape':list(logits.shape)})
        progress(args,'preflight_passed');return
    device=torch.device('cuda');random.seed(args.seed);torch.manual_seed(args.seed)
    model=PropositionEvidenceTRUA(args.model,freeze_encoder=False,relation_channels=8,
          use_relation_conditioning=True,use_goal_guidance=True,use_query_anchor=True,
          use_aggregation_branch=True,use_step_branch=True,core_type='trua',num_labels=3,local_files_only=args.local_files_only).to(device)
    loaders={s:dataset_loader(rows,tokenizer,args,s=='train') for s,rows in data.items()}
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5,weight_decay=1e-4)
    torch.manual_seed(args.seed+314159);torch.cuda.manual_seed_all(args.seed+314159)
    start=time.monotonic();history=[];best=(-1.,-1.);best_epoch=None
    checkpoint_dir=args.out/'checkpoints';checkpoint_dir.mkdir(exist_ok=True)
    for epoch in range(1,11):
        model.train();loss_sum=0.;answer_sum=0.;aux_sum=0.;n=0;preds=Counter()
        for step,batch in enumerate(loaders['train'],1):
            b=move(batch,device);logits,attention=model(b)
            answer=torch.nn.functional.cross_entropy(logits,b['label'])
            aux=evidence_ce_loss(attention,b['mask'],b['evidence']);loss=answer+aux
            assert torch.isfinite(loss),'Nonfinite training loss'
            optimizer.zero_grad();loss.backward();optimizer.step()
            loss_sum+=float(loss.detach());answer_sum+=float(answer.detach());aux_sum+=float(aux.detach());n+=1
            preds.update(logits.detach().argmax(-1).tolist())
            if step in (1,10) or step%100==0:progress(args,'training',epoch=epoch,step=step,steps_per_epoch=len(loaders['train']),elapsed_seconds=time.monotonic()-start)
        dev=evaluate(model,loaders['dev'],device,LABELS)
        history.append({'epoch':epoch,'train_loss':loss_sum/n,'answer_loss':answer_sum/n,'auxiliary_loss':aux_sum/n,'train_predicted_label_counts':dict(preds),'dev':dev})
        write_json(args.out/'validation_history.json',history)
        target=checkpoint_dir/f'epoch_{epoch}.pt';assert not target.exists()
        tmp=target.with_suffix('.tmp')
        torch.save({'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    'config':config,'epoch':epoch,'split_records':records,'optimizer':optimizer.state_dict(),
                    'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),
                    'random_state':random.getstate(),'data_order_rng':loaders['train'].generator.get_state()},tmp);tmp.replace(target)
        if selection_key(dev)>best:best=selection_key(dev);best_epoch=epoch
        write_json(args.out/'selection.json',{'epoch':best_epoch,'answer_accuracy':best[0],'evidence_at_1':best[1]})
        progress(args,'epoch_complete',epoch=epoch,selected_epoch=best_epoch,dev_accuracy=dev['accuracy'])
    payload=torch.load(checkpoint_dir/f'epoch_{best_epoch}.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(payload['state_dict'],strict=True);del payload
    test=evaluate(model,loaders['test'],device,LABELS)
    offset=0;model.eval();correct=0
    with torch.no_grad(),gzip.open(args.out/'predictions.jsonl.gz','wt') as f:
        for batch in loaders['test']:
            logits,_=model(move(batch,device))
            for row,pred,probs in zip(data['test'][offset:],logits.argmax(-1).tolist(),logits.softmax(-1).tolist()):
                rec={'id':row['id'],'label':row['label'],'prediction':pred,'probabilities':probs,'correct':int(pred==row['label'])}
                correct+=rec['correct'];f.write(json.dumps(rec)+'\n');offset+=1
    assert offset==25785 and abs(correct/offset-test['accuracy'])<1e-12
    write_json(args.out/'metrics.json',{'config':config,'selected_epoch':best_epoch,'test':test,
        'elapsed_seconds':time.monotonic()-start,
        'test_population':'Official GFaiR 25785 inputs and labels retained, no binary remapping',
        'annotation_coverage':{s:records[s]['evidence_fraction'] for s in records}})
    write_json(args.out/'complete.json',{'complete':True,'seed':args.seed,'checkpoints':10});progress(args,'complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',default='microsoft/deberta-v3-base');p.add_argument('--preflight',action='store_true')
    p.add_argument('--local-files-only', action='store_true')
    p.add_argument('--prepared', type=Path, required=True, help='Output of the GFaiR data preparation command.')
    a=p.parse_args();run(a)
