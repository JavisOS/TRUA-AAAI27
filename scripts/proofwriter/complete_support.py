"""Full fixed-cohort coverage curve from existing selection caches; no model forward."""
import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

SEEDS = [0, 1, 42]
MODELS = ['trua', 'content_matched']
KS = list(range(1, 33))

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')

def distribution(values, denominator):
    a = np.asarray(values, dtype=int)
    return {'denominator_description':denominator, 'n':len(a),
            'histogram':dict(sorted(Counter(map(int,a)).items())),
            'min':int(a.min()), 'max':int(a.max()), 'mean':float(a.mean()),
            'quantiles':{str(q):float(np.quantile(a,q)) for q in [0,.25,.5,.75,.9,.95,1]}}

def evaluate(out, run_root, prep, paired):
    started=time.time()
    out.mkdir(parents=True,exist_ok=True)
    assert not (out/'complete.json').exists(), 'Refusing to overwrite completed curve'
    prior = json.loads((paired/'summary.json').read_text())
    with np.load(paired/'aligned_arrays.npz', allow_pickle=False) as arrays:
        z = {key: arrays[key] for key in arrays.files}
    ids=z['A_ids'].tolist()
    assert len(ids)==len(set(ids))==8498
    row_index={identity:i for i,identity in enumerate(ids)}
    annotations={d:json.loads((prep/f'annotations-depth-{d}.json').read_text()) for d in (3,5)}
    first_ranks={}
    n_candidates=None; min_support=None; proof_count=None; support_sizes=None
    provenance={}
    all_checks=[]
    for model in MODELS:
        model_ranks=[]
        for seed in SEEDS:
            run=run_root/f'proofwriter_bert_{model}_seed{seed}'
            complete=json.loads((run/'complete.json').read_text())
            assert complete['complete'] and complete['reload_verified']
            meta=json.loads((run/'metrics.json').read_text())
            assert meta['split_records']==prior['shared_split_records']
            ranks=np.zeros(len(ids),dtype=np.int32)
            nc=np.zeros(len(ids),dtype=np.int32)
            ms=np.zeros(len(ids),dtype=np.int32)
            pc=np.zeros(len(ids),dtype=np.int32)
            ss=[None]*len(ids)
            hashes={}
            seen=set()
            for d in (3,5):
                cache=run/f'predictions-depth-{d}.jsonl.gz'
                hashes[cache.name]=sha(cache)
                assert hashes[cache.name]==prior['run_provenance'][f'{model}:{seed}']['files'][cache.name]['sha256']
                with gzip.open(cache,'rt') as f:
                    for line in f:
                        row=json.loads(line)
                        identity=f'D{d}:'+row['id']
                        if identity not in row_index: continue
                        assert identity not in seen
                        seen.add(identity)
                        j=row_index[identity]
                        assert row['label'] in (0,1) and row['depth'] in (3,4,5)
                        w=row['selection_weights']
                        ref=annotations[d][row['id']]
                        proofs=row['reference_proof_sets']
                        assert proofs==ref['proof_sets'] and proofs
                        assert len(w)==len(ref['sentence_ids']) and np.isfinite(w).all()
                        assert all(p and len(set(p))==len(p) and all(0<=t<len(w) for t in p) for p in proofs)
                        order=sorted(range(len(w)),key=lambda i:(-w[i],i))
                        unit_rank=np.empty(len(w),dtype=np.int32)
                        unit_rank[order]=np.arange(1,len(w)+1)
                        first=min(max(unit_rank[p]) for p in proofs)
                        for k in (3,5,10):
                            direct=any(set(p).issubset(order[:k]) for p in proofs)
                            assert direct==(first<=k)==bool(row[f'complete_support_at_{k}'])
                        assert (first<=10)==z[f'A_{model}_complete_support_at_10'][SEEDS.index(seed),j]
                        ranks[j]=first;nc[j]=len(w);ms[j]=min(map(len,proofs));pc[j]=len(proofs)
                        ss[j]=list(map(len,proofs))
            assert seen==set(ids) and (ranks>0).all() and (ranks<=nc).all()
            if n_candidates is None:
                n_candidates,min_support,proof_count,support_sizes=nc,ms,pc,ss
            else:
                assert np.array_equal(n_candidates,nc) and np.array_equal(min_support,ms) and np.array_equal(proof_count,pc) and support_sizes==ss
            model_ranks.append(ranks)
            provenance[f'{model}:{seed}']={'directory':str(run),'selected_epoch':meta['selected_epoch'],'cache_sha256':hashes,'complete_json_sha256':sha(run/'complete.json'),'metrics_json_sha256':sha(run/'metrics.json')}
            print(json.dumps({'phase':'cache_verified','model':model,'seed':seed,'elapsed':time.time()-started}),flush=True)
        first_ranks[model]=np.stack(model_ranks)
    covered={m:first_ranks[m][:,:,None]<=np.asarray(KS)[None,None,:] for m in MODELS}
    rates={m:covered[m].mean(axis=1)*100 for m in MODELS}
    delta=rates['trua']-rates['content_matched']
    curve=[]
    for ki,k in enumerate(KS):
        diagnostic=n_candidates>k
        eligible=diagnostic & (min_support<=k)
        r={'k':k,'n_examples':len(ids),'trua_mean_percent':float(rates['trua'][:,ki].mean()),'content_mean_percent':float(rates['content_matched'][:,ki].mean()),'mean_difference_pp':float(delta[:,ki].mean()),'difference_sample_sd_pp':float(delta[:,ki].std(ddof=1)),
           'all_seeds_positive':bool((delta[:,ki]>0).all()),'per_seed':{str(s):{'trua_percent':float(rates['trua'][si,ki]),'content_percent':float(rates['content_matched'][si,ki]),'difference_pp':float(delta[si,ki])} for si,s in enumerate(SEEDS)},
           'candidates_le_k':int((n_candidates<=k).sum()),'min_support_gt_k':int((min_support>k).sum()),'candidate_gt_k_n':int(diagnostic.sum()),'nontrivial_fit_n':int(eligible.sum())}
        for label,mask in [('candidate_gt_k',diagnostic),('nontrivial_fit',eligible)]:
            r[label+'_means_percent']={m:float(covered[m][:,mask,ki].mean()*100) if mask.any() else None for m in MODELS}
        curve.append(r)
    ds={'candidate_sentence_count':distribution(n_candidates,'8498 unique context-question examples; same sentence candidates for both models and every seed'),
        'minimum_reference_support_size':distribution(min_support,'one minimum annotated proof support-set size per example, n=8498'),
        'reference_proof_count':distribution(proof_count,'number of annotated proof sets per example, n=8498'),
        'all_reference_support_sizes':distribution([v for arr in support_sizes for v in arr],'each recorded annotated proof support set, including all alternatives; examples with more proofs receive more observations')}
    selected=delta[:,4:15]
    decisions={'k_5_through_15_all_mean_differences_positive':bool((selected.mean(axis=0)>0).all()),'k_5_through_15_each_seed_positive_at_every_k':bool((selected>0).all()),
               'k_5_through_15_mean_difference_range_pp':[float(selected.mean(axis=0).min()),float(selected.mean(axis=0).max())],
               'all_mean_positive_ks':[k for ki,k in enumerate(KS) if delta[:,ki].mean()>0],
               'all_seeds_positive_ks':[k for ki,k in enumerate(KS) if (delta[:,ki]>0).all()],
               'negative_mean_ks':[k for ki,k in enumerate(KS) if delta[:,ki].mean()<0],
               'exact_tie_mean_ks':[k for ki,k in enumerate(KS) if delta[:,ki].mean()==0]}
    summary={'created_at_utc':datetime.now(timezone.utc).isoformat(),'n_examples':len(ids),'n_contexts':len(set(z['A_contexts'].tolist())),'seeds':SEEDS,'k_range':KS,
             'definition':'Top min(k,N) ranked input sentence units include all input supports of at least one fixed annotated reference proof. Multiple proofs are not unioned; query anchor and padding excluded. Stable tie break is original sentence index.',
             'curve':curve,'distributions':ds,'decisions':decisions,'source_provenance':provenance,'A_ids_sha256':hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
             'new_training_runs':0,'new_gpu_forwards':0,'metric_selection':'Full k=1..32 curve requested before this computation; no K optimization. Retrospective robustness diagnostic, not preregistration or proof of k=10 preselection.',
             'audit':{'exact_fixed_A_ids':True,'all_prediction_cache_hashes_match_A':True,'reference_sets_and_sentence_counts_match_prepared_annotations':True,'all_cached_k3_k5_k10_recomputed_exactly':True,'k10_matches_A_per_example':True},
             'statistical_note':'Three-seed means and per-seed differences. No simultaneous confidence bands or claim of every-K statistical significance.'}
    save(out/'summary.json',summary)
    save(out/'distributions.json',ds)
    with (out/'curve.csv').open('w',newline='') as f:
        cols=['k','trua_mean_percent','content_mean_percent','mean_difference_pp','difference_sample_sd_pp','all_seeds_positive','candidates_le_k','min_support_gt_k','candidate_gt_k_n','nontrivial_fit_n']+[f'{m}_seed{s}' for m in ['trua','content','difference_pp'] for s in SEEDS]
        wr=csv.DictWriter(f,fieldnames=cols);wr.writeheader()
        for r in curve:
            row={k:r[k] for k in cols if k in r}
            for s in SEEDS:
                row[f'trua_seed{s}']=r['per_seed'][str(s)]['trua_percent'];row[f'content_seed{s}']=r['per_seed'][str(s)]['content_percent'];row[f'difference_pp_seed{s}']=r['per_seed'][str(s)]['difference_pp']
            wr.writerow(row)
    np.savez_compressed(out/'aligned_arrays.npz',ids=np.array(ids),contexts=z['A_contexts'],candidate_counts=n_candidates,min_support_sizes=min_support,proof_counts=proof_count,trua_first_complete_rank=first_ranks['trua'],content_first_complete_rank=first_ranks['content_matched'])
    for name,d in ds.items():
        with (out/(name+'.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['value','count','percent'])
            w.writerows((k,v,100*v/d['n']) for k,v in d['histogram'].items())
    lines=['Fixed-cohort complete-support coverage@k (k=1..32)','N=8498 unique proof-depth 3–5 T/F examples; BERT; seeds 0,1,42.','No new training, model inference, or checkpoint selection.','Coverage: all input supports of at least one annotated proof within top min(k,N).','Three-seed means; delta = TRUA - matched content. No confidence-band claims.','k  TRUA%  Content%  Delta(pp)  Seed deltas(pp)  All seeds positive']
    for r in curve:lines.append(f"{r['k']:2d} {r['trua_mean_percent']:8.4f} {r['content_mean_percent']:8.4f} {r['mean_difference_pp']:+9.4f} "+' / '.join(f"{r['per_seed'][str(s)]['difference_pp']:+.4f}" for s in SEEDS)+f" {r['all_seeds_positive']}")
    lines+=['','Decisions: '+json.dumps(decisions),'','Distribution summaries:']
    for name,d in ds.items():lines.append(name+': '+json.dumps({k:v for k,v in d.items() if k!='histogram'}))
    lines+=['','At k >= candidate count, both models necessarily return all candidate units; this is saturation, not comparative discrimination.','The full curve is retrospective. Existing cached k=3/5/10 metrics do not prove that k=10 was chosen before seeing results.']
    (out/'report.txt').write_text('\n'.join(lines)+'\n')
    plot_coverage(out, rates, delta)
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,2,figsize=(10,3.7))
    for ax,name,title in [(axs[0],'candidate_sentence_count','Candidate sentences per example'),(axs[1],'minimum_reference_support_size','Smallest annotated support set per example')]:
        hist=ds[name]['histogram'];ax.bar(list(hist),list(hist.values()),color='#447FAE');ax.set_title(title);ax.set_xlabel('Count');ax.set_ylabel('Number of examples');ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(out/'size_distributions.png',dpi=180);fig.savefig(out/'size_distributions.pdf');plt.close(fig)
    save(out/'complete.json',{'status':'complete','elapsed_seconds':time.time()-started,'new_training_runs':0,'new_gpu_forwards':0,'n_checkpoints_reused':6,'n_examples':len(ids),'all_32_budgets_reported':True,'runner_sha256':sha(Path(__file__))})
    print(json.dumps({'phase':'complete','decisions':decisions,'elapsed_seconds':time.time()-started}),flush=True)

def plot_coverage(out, rates, delta):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,1,figsize=(8,7),sharex=True,gridspec_kw={'height_ratios':[1.3,1]})
    for m,label,color in [('trua','TRUA','#2265A7'),('content_matched','Matched content','#D17B26')]:
        axs[0].plot(KS,rates[m].mean(axis=0),label=label,color=color,lw=2)
    axs[0].set_ylabel('Complete-support coverage (%)');axs[0].set_ylim(-1,101);axs[0].legend(frameon=False,loc='lower right')
    axs[0].set_title('BERT / ProofWriter: complete-support coverage across budgets')
    for si,s in enumerate(SEEDS):axs[1].plot(KS,delta[si],label=f'Seed {s}',alpha=.65,lw=1)
    axs[1].plot(KS,delta.mean(axis=0),label='Three-seed mean',color='#172B3A',lw=2.4)
    axs[1].axhline(0,color='#777',lw=.8);axs[1].set_ylabel('TRUA - content (pp)');axs[1].set_xlabel('Selected sentence budget k');axs[1].set_xticks([1,3,5,10,15,20,25,32]);axs[1].legend(frameon=False,ncol=2)
    for ax in axs:ax.grid(axis='y',color='#e5e5e5',lw=.7);ax.set_xlim(1,32)
    fig.text(.5,.01,'Fixed 8,498-example cohort; all 32 budgets reported. Curves show means and individual seeds, not confidence intervals.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.035,1,1]);fig.savefig(out/'coverage_curve.png',dpi=180);fig.savefig(out/'coverage_curve.pdf');plt.close(fig)


def redraw(csv_path, out):
    with csv_path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if [int(row['k']) for row in rows] != KS:
        raise ValueError('Coverage CSV must contain all budgets 1 through 32 in order.')
    rates = {
        model: np.array([[float(row[f'{csv_model}_seed{seed}']) for row in rows] for seed in SEEDS])
        for model, csv_model in [('trua', 'trua'), ('content_matched', 'content')]
    }
    out.mkdir(parents=True, exist_ok=False)
    plot_coverage(out, rates, rates['trua']-rates['content_matched'])


def main():
    parser = argparse.ArgumentParser(description='Compute or plot the fixed-cohort ProofWriter coverage curve.')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--paired', type=Path)
    parser.add_argument('--from-csv', type=Path, help='Redraw a released table without a checkpoint.')
    args = parser.parse_args()
    if args.from_csv:
        if args.run_root or args.prepared or args.paired:
            parser.error('--from-csv cannot be combined with rank-cache inputs.')
        redraw(args.from_csv, args.out)
    else:
        if not all((args.run_root, args.prepared, args.paired)):
            parser.error('Supply --run-root, --prepared and --paired to recompute the curve.')
        evaluate(args.out, args.run_root, args.prepared, args.paired)


if __name__ == '__main__':
    main()
