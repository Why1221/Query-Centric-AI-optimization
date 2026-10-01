"""CPU TPC-DS comparisons, batch-size ablations and shared-label execution."""
from __future__ import annotations
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import time
import duckdb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import experiments as helper
import estimators as core
import shared


def settings_for(config, query):
    settings = dict(threshold=config['S2_THRESHOLD'], audit_sample_pct=config['S2_AUDIT_SAMPLE_PCT'],
                    min_samples_leaf=config['S2_MIN_SAMPLES_LEAF'], sample_pcts=config['S2_SAMPLE_PCTS'])
    settings.update(config['S2_QUERY_OVERRIDES'].get(str(query), {}))
    return settings


def connect(args):
    if args.database:
        if not args.database.is_file():
            raise FileNotFoundError(args.database)
        return duckdb.connect(str(args.database.resolve()), read_only=True, config={'threads': 1})
    directory = args.csv_dir.resolve()
    con = duckdb.connect(config={'threads': 1})
    con.execute((directory/'schema.sql').read_text())
    load = (directory/'load.sql').read_text()
    def absolute(match):
        path = directory / Path(match.group(1)).name
        if not path.is_file():
            raise FileNotFoundError(path)
        return "FROM '"+str(path).replace("'", "''")+"'"
    con.execute(re.sub(r"FROM\s+'([^']+)'", absolute, load, flags=re.IGNORECASE))
    return con


def fit_xgb(x, labels, train, rest, seed):
    from xgboost import XGBClassifier
    start = time.perf_counter()
    if len(np.unique(labels[train])) == 1:
        return np.full(len(rest), labels[train][0], dtype=float), 0., 0.
    pos = int(labels[train].sum())
    model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=.1, tree_method='hist',
                          device='cpu', n_jobs=1, subsample=1., colsample_bytree=1.,
                          random_state=seed, scale_pos_weight=(len(train)-pos)/pos)
    model.fit(x[train], labels[train])
    fit = time.perf_counter()-start
    start = time.perf_counter()
    prob = model.predict_proba(x[rest])[:, list(model.classes_).index(1)]
    return prob, fit, time.perf_counter()-start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--database', type=Path)
    inputs.add_argument('--csv-dir', type=Path, default=ROOT/'db')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--queries', type=int, nargs='+', default=[7,13,50,52,53,54,55,56])
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--methods', nargs='+', choices=['aqp','pm','bargain','shared'], default=['aqp','pm','shared'])
    parser.add_argument('--predictors', nargs='+', choices=['dt','logistic','xgb'], default=['dt'])
    parser.add_argument('--train-pcts', type=float, nargs='+')
    parser.add_argument('--batch-pcts', type=float, nargs='+', default=[1.])
    parser.add_argument('--fixed-draw-budget', action='store_true', help='Also compare batch sizes at a matched cumulative draw budget')
    parser.add_argument('--label-rates', nargs='+', default=['natural'], choices=['natural','0.3','0.5'])
    parser.add_argument('--noise-rates', type=float, nargs='+', default=[0.])
    parser.add_argument('--targets', type=float, nargs='+', default=[.9,.95,.99])
    parser.add_argument('--config', type=Path, default=ROOT/'configs/defaults.json')
    args = parser.parse_args()
    if args.repeats < 1 or not set(args.queries) <= {7,13,50,52,53,54,55,56}:
        parser.error('Use supported queries and a positive repeat count')
    if any(not 0 < p < 100 for p in (args.train_pcts or [])+args.batch_pcts):
        parser.error('Sampling percentages must be between 0 and 100')
    if any(not 0 <= r <= 1 for r in args.noise_rates) or any(not 0 < t < 1 for t in args.targets):
        parser.error('Invalid noise rate or accuracy target')
    config = json.loads(args.config.read_text())
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(status='running', args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                    config=config, versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','duckdb']},
                    cpu_threads=1, oracle='known predicate labels; no live upstream inference', populations=[])
    manifest['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*Path(__file__).parent.glob('*.py'),ROOT/'experiments.py',*sorted((ROOT/'tpc-ds').rglob('*.sql'))]}
    if 'bargain' in args.methods:
        import BARGAIN
        package=Path(BARGAIN.__file__).parent
        manifest['bargain_sha256']={str(p.relative_to(package)):hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in sorted(package.rglob('*.py'))}
    def save():
        (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    save()
    rows, traces, joint = [], [], []
    with threadpool_limits(limits=1), connect(args) as con:
        for q in args.queries:
            helper.drop_temp_tables(con)
            con.execute((ROOT/f'tpc-ds/{q}/query_prepare.sql').read_text())
            data = con.execute('SELECT * FROM pred_table').fetchdf()
            if not len(data):
                raise ValueError(f'Q{q} is empty; use scale factor 1 or larger')
            clean = data.label.to_numpy(int)
            column = helper.resolve_agg_column(q)
            values = data[column].fillna(0).to_numpy(float) if column else None
            method = helper.QUERY_CONFIGS[q]['method']
            x, _ = helper.encode_features(data, helper.get_feature_columns(data,q))
            settings = settings_for(config,q)
            manifest['populations'].append(dict(query=q, rows=len(clean), aggregate=method,
                label_sha256=hashlib.sha256(clean.tobytes()).hexdigest(),
                feature_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
            for label_rate in args.label_rates:
                base = clean.copy()
                if label_rate != 'natural':
                    index = 1 if label_rate == '0.3' else 2
                    base = core.adjust_labels_to_target_rate(base,float(label_rate),
                              np.random.default_rng(42+q*100000+index*1000))
                for noise in args.noise_rates:
                    labels = core.noise_labels(base,noise,np.random.default_rng(42+q).permutation(len(base)))
                    truth = core.aggregate(labels,values,method)
                    meta = dict(query=q,label_rate=label_rate,noise_rate=noise,n_rows=len(labels),aggregate=method)
                    if 'shared' in args.methods:
                        joint.extend({**meta,**r} for r in shared.replay(q,x,labels,values,method,settings,helper,core,args.repeats))
                    for repeat in range(args.repeats):
                        if 'aqp' in args.methods:
                            for pct in args.batch_pcts:
                                if args.fixed_draw_budget:
                                    fixed=core.fixed_draw_trial(labels,values,method,42+q*1000000+repeat,core,pct)
                                    rows.append({**meta,'repeat':repeat,'method':'aqp','predictor':'none','train_pct':0,
                                                 'batch_pct':pct,'endpoint':'fixed_draw_budget',**fixed})
                                trace = core.aqp_trial(labels,values,method,42+q*1000000+repeat,core,draw_pct=pct)
                                traces.extend({**meta,'repeat':repeat,'batch_pct':pct,**r} for r in trace)
                                stop = core.plateau_index([r['halfwidth_pct'] for r in trace])
                                for endpoint, idx in [('round_cap',24),('plateau',24 if stop is None else stop)]:
                                    rows.append({**meta,'repeat':repeat,'method':'aqp','predictor':'none','train_pct':0,
                                        'batch_pct':pct,'endpoint':endpoint,**trace[idx],
                                        'stop_reason':'plateau' if endpoint=='plateau' and stop is not None else 'round_cap'})
                        if not {'pm','bargain'} & set(args.methods):
                            continue
                        for pct in args.train_pcts or settings['sample_pcts']:
                            ntrain = helper.sample_pct_to_rows(pct,len(labels))
                            seed = helper.DEFAULT_RANDOM_SEED+q*100000+ntrain*100+repeat
                            train, rest, dtprob, rng, dtfit, dtpred = core.fit_shared_proxy(x,labels,ntrain,seed)
                            for name in args.predictors:
                                if name=='dt':
                                    prob, fit, pred = dtprob, dtfit, dtpred
                                elif name=='logistic':
                                    prob, info = core.fit_logistic(x,labels,train,rest,seed)
                                    if not info['converged']:
                                        raise RuntimeError(f'Logistic regression did not converge: {info}')
                                    fit,pred = info['fit_seconds'],info['predict_seconds']
                                else:
                                    prob,fit,pred = fit_xgb(x,labels,train,rest,seed)
                                common = dict(**meta,repeat=repeat,seed=seed,predictor=name,train_pct=pct,batch_pct=0,
                                              endpoint='completed',fit_seconds=fit,predict_seconds=pred)
                                results = []
                                if 'pm' in args.methods:
                                    r = core.run_pm(helper,labels,values,method,train,rest,prob,copy.deepcopy(rng),settings)
                                    results.append(dict(method='pm',**r))
                                if 'bargain' in args.methods:
                                    from bargain_adapter import run_bargain
                                    for target in args.targets:
                                        effective = core.remaining_target(target,len(labels),ntrain)
                                        r,_ = run_bargain(labels,values,method,train,rest,prob,effective,.05,seed)
                                        r.update(at_target=target,at_target_remaining=effective)
                                        results.append(dict(method='bargain',**r))
                                for r in results:
                                    rows.append({**common,**r,**core.error_metrics(r['estimated_agg'],truth),
                                                 'oracle_call_pct':100*r['total_oracle_rows']/len(labels)})
            print(f'Q{q}: {len(clean)} rows completed',flush=True)
            if rows:
                frame = pd.DataFrame(rows)
                frame.to_csv(out/'runs.csv',index=False)
                keys = ['query','label_rate','noise_rate','method','predictor','train_pct','batch_pct','endpoint']
                if 'at_target' in frame:
                    keys.append('at_target')
                frame.groupby(keys,dropna=False).agg(
                    runs=('repeat','size'),defined_runs=('aggregate_defined','sum'),
                    error_mean_pct=('aggregate_error_pct','mean'),error_p25_pct=('aggregate_error_pct',lambda s:s.quantile(.25)),
                    error_p75_pct=('aggregate_error_pct',lambda s:s.quantile(.75)),
                    calls_mean_pct=('oracle_call_pct','mean')).reset_index().to_csv(out/'summary.csv',index=False)
            if traces:
                pd.DataFrame(traces).to_csv(out/'aqp_traces.csv',index=False)
            if joint:
                pd.DataFrame(joint).to_csv(out/'shared_runs.csv',index=False)
            save()
    manifest['status']='complete'
    save()


if __name__=='__main__':
    main()
