"""CPU-only preparation, population checks, and provenance for the queued tasks."""
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
import argparse
from pathlib import Path

from trua.datasets._proposition_benchmarks import _split_sentences, _proof_ids
from trua.analysis.runtime import write_json


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for c in iter(lambda:f.read(4*1024*1024),b''):h.update(c)
    return h.hexdigest()

def norm(s):return ' '.join(s.replace('_',' ').casefold().strip().rstrip('.!?').split())
def context_key(sentences):return hashlib.sha256(json.dumps(sorted(norm(s) for s in sentences)).encode()).hexdigest()
def key(sentences,query):return (context_key(sentences),norm(query))
def label(x):return {'true':1,'false':0,'unknown':2}[str(x).lower()]

def rule_key(clauses):
    return json.dumps(sorted((int(p),str(pred).lower(),tuple(norm(a) for a in args)) for p,pred,args in clauses))

def source_rule_key(rep):
    atoms=re.findall(r'\("([^"]+)" "([^"]+)" "([^"]+)" "([+~-])"\)',rep)
    assert atoms,rep
    result=[]
    for i,(subject,relation,obj,sign) in enumerate(atoms):
        polarity=int(sign=='+')
        if i<len(atoms)-1:polarity=1-polarity
        subject='x' if subject in ('someone','something') else subject
        if relation=='is':predicate=obj;args=[subject]
        else:
            predicate={'eats':'eat','needs':'need','likes':'like','chases':'chase','visits':'visit','sees':'see'}.get(relation,relation)
            args=[subject,obj]
        result.append([polarity,predicate,args])
    return rule_key(result)

def semantic_key(facts,rules,query):
    return (hashlib.sha256(json.dumps([sorted(facts),sorted(rules)]).encode()).hexdigest(),norm(query))

def noise(archive, out_root):
    out_root.mkdir(parents=True, exist_ok=False)
    sources={1:'7c5b0e70',2:'06b8f2a1',3:'523348e6',4:'d83ecc3e'}
    names={1:'clean',2:'supporting',3:'irrelevant',4:'disconnected'}
    records=[]
    with zipfile.ZipFile(archive) as outer:
        for task,name in names.items():
            dst=out_root/name;dst.mkdir(parents=True,exist_ok=True)
            for length in (2,3):
                # Canonical clean-trained robustness release for all length-3 tests;
                # each type's official release supplies its missing length-2 test.
                folder=sources[task] if length==2 else sources[1]
                filename=f'{task}.{length}_test.csv'
                with zipfile.ZipFile(io.BytesIO(outer.read(f'data_emnlp_final/data_{folder}.zip'))) as inner:
                    data=inner.read(filename)
                (dst/filename).write_bytes(data)
                rows=list(csv.DictReader(io.StringIO(data.decode())))
                assert all(r['task_name']==f'task_{task}.{length}' for r in rows)
                records.append({'type':name,'length':length,'n_raw':len(rows),
                                'archive_member':f'data_{folder}.zip/{filename}',
                                'path':(dst/filename).relative_to(out_root).as_posix(),'sha256':sha(dst/filename)})
    write_json(out_root/'sources.json',{'source':'https://drive.google.com/file/d/1SEq_e1IVCDDzsBIBhoUQ5pOVH5kxRoZF/view',
        'archive_sha256':sha(archive),'task_mapping':'https://github.com/facebookresearch/clutrr#tasks',
        'files':records,'drop_interpretation':'Different released test populations, not paired edits; show each length and pooled results.'})

def gfair(gfair_root, proofwriter_meta_root, out_root):
    out_root.mkdir(parents=True, exist_ok=False)
    report={};members={}
    for split,n_expected in [('train',89918),('dev',13286),('test',25785)]:
        source=proofwriter_meta_root/f'meta-{split}.jsonl';index={};duplicate_keys=0
        for line in source.open():
            item=json.loads(line)
            units=list(item.get('triples',{}).items())+list(item.get('rules',{}).items())
            signatures={uid:('f:'+norm(u['text']) if uid.startswith('triple') else 'r:'+source_rule_key(u['representation'])) for uid,u in units}
            facts=[sig for uid,sig in signatures.items() if uid.startswith('triple')]
            rules=[sig for uid,sig in signatures.items() if uid.startswith('rule')]
            for qid,q in item['questions'].items():
                ids=_proof_ids(q) if label(q['answer'])!=2 else set()
                rec={'source_id':f"{item['id']}_{qid}",'label':label(q['answer']),
                     'depth':int(q.get('QDep',-1)),'strategy':q.get('strategy','unspecified'),
                     'support_signatures':sorted(set(signatures[uid] for uid in ids if uid in signatures)),
                     'contains_default_negation':any('"~"' in u.get('representation','') for uid,u in units if uid in ids)}
                k=semantic_key(facts,rules,q['question'])
                if k in index:
                    duplicate_keys+=1
                    assert all(index[k][v]==rec[v] for v in ('label','depth','support_signatures')), (split,k,'ambiguous annotation')
                else:index[k]=rec
        original=gfair_root/f'{split}.jsonl'
        # GFaiR stores orig_rules only on the first question of a shared theory.
        # Recover that context-level metadata without borrowing labels or proofs from another question.
        context_rules={}
        for line in original.open():
            item=json.loads(line)
            if 'orig_rules' not in item.get('meta',{}):continue
            context=item['context'].split('$query$',1)[0]
            ck=context_key(_split_sentences(context))
            signatures={norm(r[-1]):'r:'+rule_key(r[0]) for r in item['meta']['orig_rules']}
            if ck in context_rules:assert context_rules[ck]==signatures
            context_rules[ck]=signatures
        destination=out_root/f'{split}.prepared.jsonl'
        counts=Counter();matched=0;missing=[];context_hashes=set();ids=set();no_support=Counter();label_disagreements=[]
        with destination.open('w') as out:
            for line in original.open():
                item=json.loads(line);context,query=item['context'].split('$query$',1)
                sentences=_split_sentences(context)
                rule_signatures=context_rules.get(context_key(sentences),{})
                unit_signatures=[rule_signatures.get(norm(s),'f:'+norm(s)) for s in sentences]
                k=semantic_key([s for s in unit_signatures if s.startswith('f:')],[s for s in unit_signatures if s.startswith('r:')],query)
                if k not in index:
                    missing.append(item['id'])
                    ref={'source_id':'unmatched','label':None,'depth':-1,'strategy':'unmatched',
                         'support_signatures':[],'contains_default_negation':False}
                else:ref=index[k]
                y=label(item['answer'])
                if y!=ref['label']:
                    label_disagreements.append({'id':str(item['id']),'source_id':ref['source_id'],'gfair_label':y,'source_label':ref['label']})
                # Never overwrite the official GFaiR target with a joined source label.
                # Mismatched proof labels cannot supervise this question; answer supervision remains.
                valid_proof=y==ref['label'] and y!=2 and not ref['contains_default_negation']
                evidence=[int(s in ref['support_signatures']) if valid_proof else 0 for s in unit_signatures]
                assert not set(ref['support_signatures'])-set(unit_signatures)
                if not any(evidence):no_support[y]+=1
                ident=str(item['id']);assert ident not in ids;ids.add(ident)
                row={'id':ident,'context':context.strip(),'query':query.strip(),'sentences':sentences,
                     'evidence_labels':evidence,'label':y,'depth':ref['depth'],
                     'context_id':k[0],'question_id':ref['source_id'],
                     'strategy':ref['strategy'],'source_file':original.name,'proof_label_matches':y==ref['label'],
                     'annotation_available':bool(any(evidence)),'source_proof_has_default_negation':ref['contains_default_negation']}
                out.write(json.dumps(row)+'\n');matched+=1;counts[y]+=1;context_hashes.add(k[0])
        report[split]={'n':matched,'expected':n_expected,'missing_count':len(missing),'missing_ids':missing[:20],
                       'labels':dict(counts),'no_evidence':dict(no_support),'raw_sha256':sha(original),
                       'prepared_sha256':sha(destination),'annotation_source':source.name,'annotation_source_sha256':sha(source),
                       'duplicate_source_keys':duplicate_keys,'unique_contexts':len(context_hashes),
                       'label_disagreements':label_disagreements,'label_disagreement_count':len(label_disagreements)}
        write_json(out_root/'alignment.json',report)
        assert matched==n_expected,(split,matched,n_expected)
        members[split]=context_hashes
    report['context_overlaps']={f'{a}/{b}':len(members[a]&members[b]) for a,b in [('train','dev'),('train','test'),('dev','test')]}
    report['passed']=all(v==0 for v in report['context_overlaps'].values())
    report['label_mapping']={'false':0,'true':1,'unknown':2}
    report['evidence_source']='Deterministic join to official OWA depth-3ext by normalized facts, canonical signed rule clauses, and query; supports mapped by clause signature. GFaiR inputs/labels retained. Unmatched, label-disagreeing, Unknown, or default-negation-dependent source proofs get answer supervision only. No rule-only or first-sentence heuristic.'
    write_json(out_root/'alignment.json',report)
    assert report['passed'], 'Official GFaiR context overlap requires explicit reporting before launch'

def main():
    parser = argparse.ArgumentParser(description='Prepare supplemental data from official archives.')
    tasks = parser.add_subparsers(dest='task', required=True)
    n = tasks.add_parser('clutrr-noise', help='Extract the fixed official CLUTRR test views.')
    n.add_argument('--archive', type=Path, required=True)
    n.add_argument('--out', type=Path, required=True)
    g = tasks.add_parser('gfair', help='Align reference evidence while retaining the official GFaiR labels.')
    g.add_argument('--gfair-root', type=Path, required=True)
    g.add_argument('--proofwriter-meta-root', type=Path, required=True)
    g.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.task == 'clutrr-noise':
        noise(args.archive, args.out)
    else:
        gfair(args.gfair_root, args.proofwriter_meta_root, args.out)


if __name__ == '__main__':
    main()

