# Run as ONE cell in the current integrated BAF notebook, BEFORE Test.
# Original 88 trials remain unchanged. Only missing Python matches will be fitted.
import os, sys, json, time, math, signal, shutil, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
import pyspark
import joblib
import matplotlib.pyplot as plt

# 1. Verify the current run and the existing isolated training worker.
assert ROOT.name == 'b4f2d4bd809d0e5b', 'Wrong BAF run'
assert ready('selection') and ready('rf_selection'), 'Finish primary training first'
assert not any((ROOT/p).exists() and any((ROOT/p).iterdir())
               for p in ['test','rf_test']), 'Test already started: stop and document chronology'
WORKER = Path('/content/baf_integrated_worker.py')
assert sha256(WORKER) == load_json(ROOT/'worker_sha256.json')['sha256'], 'Worker changed'
assert CONFIG['threads'] == THREADS == 2
assert CONFIG['seed'] == SEED and len(FCOLS) == 83

selected = (load_json(ROOT/'selection/decision.json')['selected'] +
            load_json(ROOT/'rf_selection/decision.json')['selected'])
assert len(selected) == 24
original = {(r['engine'],r['model'],r['strategy']):r for r in selected}
assert len(original) == 24
for r in selected:
    assert ready(r['trial']) and read_trial(r['trial']) == r
    assert r['status'] == 'accepted'

# Same session, CPU, core budget and RAM are required for timing comparisons.
current_hw = {
    'cpu':subprocess.getoutput("grep -m1 'model name' /proc/cpuinfo"),
    'logical_cores':os.cpu_count(),
    'ram_bytes':psutil.virtual_memory().total,
    'threads':THREADS,
    'affinity':sorted(os.sched_getaffinity(0)),
    'session_id':SESSION_ID,
    'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip()
}
assert all(r['hardware'] == current_hw for r in selected), (
    'Hardware/session mismatch. Original results are safe; do NOT start the benchmark.'
)

# 2. Check exact local file identity; Test files are not read.
def checked_data(stage):
    assert ready(stage), stage
    entry = load_json(ROOT/'data_manifest.json')[stage]
    source = stage_dir(stage)
    assert str(source) == entry['path']
    assert sha256(source/'done.json') == entry['marker_sha256']
    path = LOCAL_DATA/(stage+'.parquet')
    assert sha256(path) == load_json(source/'done.json')['files']['data.parquet'], stage
    return path

keys = sorted({r['data_key'] for r in selected})
stages = ['encoded_train' if k == 'original' else 'smote_fixed_'+k for k in keys]
for stage in stages+['encoded_validation']:
    checked_data(stage)
    checked_data('lr_'+stage)

# Read the actual Spark model parameters, not guessed defaults.
def spark_params(record):
    folder = ROOT/record['trial']/'model/metadata'
    files = sorted(folder.glob('part-*'))
    assert len(files) == 1, f'Unexpected metadata: {folder}'
    meta = load_json(files[0])
    assert meta['sparkVersion'] == '4.0.1'
    return {**meta.get('defaultParamMap',{}),**meta['paramMap']}

# Verify Spark's sqrt rounding in the INSTALLED JAR (no model fit).
# Spark uses ceil(sqrt(p)); sklearn's sqrt uses floor for integer count.
jar = list((Path(pyspark.__file__).parent/'jars').glob('spark-mllib_2.13-4.0.1.jar'))
javap = shutil.which('javap')
if not javap and shutil.which('java'):
    candidate = Path(shutil.which('java')).resolve().with_name('javap')
    if candidate.is_file(): javap = str(candidate)
assert len(jar) == 1 and javap, 'Cannot inspect Spark JAR; no training started'
bytecode = subprocess.check_output([
    javap,'-classpath',str(jar[0]),'-c','-p',
    'org.apache.spark.ml.tree.impl.DecisionTreeMetadata$'
],text=True)
lines = bytecode.splitlines()
sqrt_blocks = ['\n'.join(lines[i:i+8]) for i,line in enumerate(lines)
               if 'invoke' in line and '.sqrt:' in line]
assert any('ceil' in block for block in sqrt_blocks), (
    'Spark sqrt rounding was not verified. No training started.'
)
spark_feature_count = math.ceil(math.sqrt(len(FCOLS)))
print('RF effective candidate features: Python old =',int(math.sqrt(len(FCOLS))),
      '| Spark =',spark_feature_count,'| Python matched =',spark_feature_count)

# 3. Build a fixed reference-based plan (no new Grid Search).
OUT = ROOT/'controlled_benchmark_v1'
OUT.mkdir(exist_ok=True)
plan = []
strategies = ['baseline','weights','smote','hybrid']

for model in ['LR','DT','RF']:
    for strategy in strategies:
        p = original['python',model,strategy]
        s = original['spark',model,strategy]
        assert p['data_key'] == s['data_key']
        stage = 'encoded_train' if s['data_key']=='original' else 'smote_fixed_'+s['data_key']
        weighted = strategy in ['weights','hybrid']
        # Validate the *actual* weights in the exact training file.
        info = pd.read_parquet(
            LOCAL_DATA/(('lr_' if model=='LR' else '')+stage+'.parquet'),
            columns=['label','sample_weight']
        )
        assert len(info) == s['train_rows'] == p['train_rows']
        assert np.isfinite(info.sample_weight).all() and (info.sample_weight>0).all()
        S = (float(info.sample_weight.to_numpy(dtype=np.float64).sum())
             if weighted else float(len(info)))
        sp = spark_params(s)
        assert sp.get('weightCol','') == ('sample_weight' if weighted else '')
        reuse = None
        max_features = None

        if model == 'LR':
            assert sp['elasticNetParam'] == 0.0 and sp['standardization'] == False
            assert sp['family'] == 'binomial' and sp['fitIntercept'] == True
            assert sp['maxIter'] == 1000 and sp['tol'] == TOL
            lam = float(sp['regParam'])
            assert lam > 0 and lam == s['params']['regParam']
            # sklearn L2 coefficient in a mean weighted objective is 1/(C*S).
            params = {'C':1.0/(lam*S)}
            assert np.isclose(1.0/(params['C']*S),lam,rtol=1e-12)

        else:
            assert sp['impurity'] == 'gini' and sp['maxBins'] == 32
            assert sp['minInfoGain'] == 0.0 and sp['minWeightFractionPerNode'] == 0.0
            assert sp['seed'] == SEED
            params = {'max_depth':int(sp['maxDepth']),
                      'min_samples_leaf':int(sp['minInstancesPerNode'])}
            if model == 'RF':
                assert sp['featureSubsetStrategy'] == 'sqrt'
                assert sp['bootstrap'] == True and sp['subsamplingRate'] == 1.0
                params['n_estimators'] = int(sp['numTrees'])
                max_features = spark_feature_count
            elif strategy == 'baseline':
                # Reuse the original DT Grid Search trial at Spark's depth and leaf.
                candidates = [n for n,_,_,q,_,_ in baseline_plan('python','DT') if q==params]
                assert len(candidates)==1 and ready(candidates[0])
                rr = read_trial(candidates[0])
                assert rr['status']=='accepted' and rr['hardware']==current_hw
                reuse = candidates[0]

        trial = reuse or f'controlled_benchmark_v1/trials/python_{model}_{strategy}'
        plan.append(dict(model=model,strategy=strategy,data_key=s['data_key'],
                         python_original=p['trial'],spark_reference=s['trial'],
                         python_matched=trial,python_params=params,
                         spark_params=s['params'],rf_max_features=max_features,
                         weight_sum=S,rows=len(info),reuse=bool(reuse)))

assert len(plan)==12 and sum(not r['reuse'] for r in plan)==11
plan_file=OUT/'plan.json'
if plan_file.exists():
    assert load_json(plan_file)==plan, 'Existing benchmark plan differs; no overwrite'
else:
    write_json(plan_file,plan)

display(pd.DataFrame(plan)[['model','strategy','rows','weight_sum','python_params',
                            'spark_params','rf_max_features','reuse']])
print('12 matched pairs = 11 new Python fits + 1 verified DT reuse. No Spark refits.')

# 4. Reuse the original worker in an isolated process.
# Existing worker file is NOT modified. Override only RF candidate feature count
# in memory for this supplementary worker, to match the verified Spark count.
runner = OUT/'controlled_runner.py'
runner_source = r'''
import sys, runpy, json, gc
from pathlib import Path
import pandas as pd

worker, root, plan_path = sys.argv[1:]
sys.argv = [worker,root,'python','controlled']
loaded = runpy.run_path(worker,run_name='controlled_import')
g = loaded['python_trial'].__globals__
assert callable(g['retry_fit']), 'Original fit helper is missing'
plan = json.loads(Path(plan_path).read_text())
original_builder = g['python_model']
count = {r['rf_max_features'] for r in plan if r['model']=='RF'}
assert len(count)==1
count = count.pop()
def matched_builder(model,params,cap):
    est = original_builder(model,params,cap)
    if model=='RF':
        est.set_params(max_features=count)
    return est
g['python_model'] = matched_builder
for model in ['LR','DT','RF']:
    valid = pd.read_parquet(g['local_path'](g['model_stage']('encoded_validation',model)))
    Xv = valid[g['FCOLS']].to_numpy()
    yv = valid.label.to_numpy()
    for i,r in enumerate([x for x in plan if x['model']==model],1):
        if r['reuse']:
            assert g['ready'](r['python_matched'])
            print('REUSE matched:',r['python_matched'],flush=True)
            continue
        g['python_trial'](r['python_matched'],model,r['strategy'],r['data_key'],
                          r['python_params'],'controlled_matched',i,valid,Xv,yv)
        result = g['read_trial'](r['python_matched'])
        assert result['status']=='accepted', 'Nonconverged diagnostic; stop before Test'
    g['PY_CACHE'].update(key=None,arrays=None)
    del valid,Xv,yv
    gc.collect()
print('CONTROLLED WORKER COMPLETE',flush=True)
'''
if runner.exists():
    assert runner.read_text()==runner_source, 'Runner changed; no overwrite'
else:
    runner.write_text(runner_source)

if not all(ready(r['python_matched']) for r in plan):
    env = os.environ.copy()
    env.update(BAF_SESSION_ID=SESSION_ID,BAF_LOCAL_DATA=str(LOCAL_DATA),
               PYTHONUNBUFFERED='1',SPARK_LOCAL_IP='127.0.0.1',
               OMP_NUM_THREADS=str(THREADS),OPENBLAS_NUM_THREADS=str(THREADS),
               MKL_NUM_THREADS=str(THREADS))
    t = time.perf_counter()
    with subprocess.Popen([sys.executable,'-u',str(runner),str(WORKER),str(ROOT),str(plan_file)],
                           env=env, stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                           text=True,bufsize=1,start_new_session=True) as proc:
        try:
            for line in proc.stdout: print(line,end='',flush=True)
            rc=proc.wait()
        except BaseException:
            try: os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL); proc.wait()
            raise
    write_json(OUT/f'phase_{time.time_ns()}.json',{'seconds':time.perf_counter()-t,'exit_code':rc})
    assert rc==0,'Controlled worker stopped; completed checkpoints are safe'
else:
    print('All controlled trials already verified.')

# 5. Show original and matched results side by side (Validation ONLY).
def report_pairs(mode):
    rows=[]
    for row in plan:
        a=read_trial(row['python_original'] if mode=='optimized' else row['python_matched'])
        b=read_trial(row['spark_reference'])
        assert all(r['status']=='accepted' and r['hardware']==current_hw for r in [a,b])
        assert a['data_key']==b['data_key'] and a['train_rows']==b['train_rows']
        if mode=='matched':
            assert a['params']==row['python_params']
            if row['model']=='RF':
                fitted=joblib.load(ROOT/a['trial']/'model.joblib')
                assert fitted.max_features==row['rf_max_features']
                assert all(t.max_features_==row['rf_max_features'] for t in fitted.estimators_)
        result={'comparison':mode,'model':row['model'],'strategy':row['strategy'],
                'rows':row['rows'],'python_trial':a['trial'],'spark_trial':b['trial'],
                'python_params':json.dumps(a['params'],sort_keys=True),
                'spark_params':json.dumps(b['params'],sort_keys=True),
                'python_RF_candidate_features': (
                    int(math.sqrt(len(FCOLS))) if mode=='optimized' else row['rf_max_features']
                ) if row['model']=='RF' else None,
                'spark_RF_candidate_features':row['rf_max_features'],
                'spark_speedup_vs_python':a['train_seconds']/b['train_seconds'],
                'python_speedup_vs_spark':b['train_seconds']/a['train_seconds'],
                'same_recorded_hardware_session':True}
        for field in ['train_seconds','successful_fit_seconds','train_peak_rss_mb',
                      'train_incremental_peak_mb','fit_attempt_count','data_load_seconds',
                      'validation_seconds','train_score_seconds',
                      'threshold_and_metrics_seconds','model_save_seconds',
                      'result_save_seconds','trial_wall_seconds','training_cache_hit',
                      'validation_AP','validation_ROC_AUC','validation_F1',
                      'validation_precision','validation_recall','validation_FPR','threshold']:
            result['python_'+field]=a.get(field)
            result['spark_'+field]=b.get(field)
        rows.append(result)
    return pd.DataFrame(rows)

before=report_pairs('optimized')
after=report_pairs('matched')
before.to_csv(OUT/'01_original_optimized_comparison.csv',index=False)
after.to_csv(OUT/'02_matched_computational_comparison.csv',index=False)
both=pd.concat([before,after],ignore_index=True)
both.to_csv(OUT/'03_both_comparisons.csv',index=False)
summary=both.groupby(['comparison','model'],as_index=False)[['python_train_seconds','spark_train_seconds']].sum()
summary['python_speedup_vs_spark']=summary.spark_train_seconds/summary.python_train_seconds
summary.to_csv(OUT/'03b_fit_time_summary_by_model.csv',index=False)

# All 12 previously matched DT baseline-grid pairs.
grid=[]
for p,s in zip(baseline_plan('python','DT'),baseline_plan('spark','DT')):
    a=read_trial(p[0]); b=read_trial(s[0])
    assert ready(a['trial']) and ready(b['trial'])
    assert a['params']['max_depth']==b['params']['maxDepth']
    assert a['params']['min_samples_leaf']==b['params']['minInstancesPerNode']
    same=a['hardware']==b['hardware']==current_hw
    grid.append(dict(depth=a['params']['max_depth'],min_leaf=a['params']['min_samples_leaf'],
                     python_fit_seconds=a['train_seconds'],spark_fit_seconds=b['train_seconds'],
                     spark_speedup_vs_python=a['train_seconds']/b['train_seconds'] if same else None,
                     python_speedup_vs_spark=b['train_seconds']/a['train_seconds'] if same else None,
                     same_session=same))
pd.DataFrame(grid).to_csv(OUT/'04_matched_DT_grid.csv',index=False)

# Actual original fit cost includes LR feasibility/preflight fits, de-duplicated
# from the promoted canonical trial records. New costs count only new fits.
primary=(pd.read_csv(ROOT/'selection/all_training_trials.csv')['trial'].tolist()+
         pd.read_csv(ROOT/'rf_selection/rf_validation_trials.csv')['trial'].tolist())
assert len(primary)==88 and len(set(primary))==88
old_records=[read_trial(n) for n in primary]
actual={r['trial']:r for r in old_records if 'candidate_trial' not in r}
for d in (ROOT/'lr_candidates').glob('*/*/*/done.json'):
    name=str(d.parent.relative_to(ROOT))
    assert ready(name)
    rr=read_trial(name); actual[rr['trial']]=rr
new_records=[read_trial(r['python_matched']) for r in plan if not r['reuse']]
cost=pd.DataFrame([
    dict(scope='original_actual',engine=e,fit_calls=sum(r['fit_attempt_count'] for r in actual.values() if r['engine']==e),
         fit_seconds=sum(r['train_seconds'] for r in actual.values() if r['engine']==e))
    for e in ['python','spark']
]+[dict(scope='additional_matched_only',engine='python',
        fit_calls=sum(r['fit_attempt_count'] for r in new_records),
        fit_seconds=sum(r['train_seconds'] for r in new_records))])
cost.to_csv(OUT/'05_actual_fit_cost_no_double_count.csv',index=False)
pd.DataFrame(list(actual.values())).to_csv(OUT/'06_original_actual_fits.csv',index=False)

# Freeze models and thresholds for a LATER independent Test stage.
frozen=[]
for r in plan:
    frozen.extend([read_trial(r['python_matched']),read_trial(r['spark_reference'])])
write_json(OUT/'matched_selection_before_test.json',{'selected':frozen,'rule':'Spark references fixed from validation; no Test read'})
pd.DataFrame(frozen).to_csv(OUT/'matched_selection_before_test.csv',index=False)

cols=['model','strategy','python_train_seconds','spark_train_seconds',
      'python_speedup_vs_spark','python_validation_F1','spark_validation_F1']
print('\nORIGINAL TUNED MODELS (NOT fully parameter-matched)')
display(before[cols])
print('\nMATCHED COMMON-PARAMETER BENCHMARK (same data/session)')
display(after[cols])
print('\nSELECTED FIT-TIME TOTALS (by comparison and model)')
display(summary)
print('\nACTUAL RESEARCH TRAINING COST (NO DOUBLE COUNT)')
display(cost)
for label,table in [('original_optimized',before),('controlled_matched',after)]:
    ax=table.set_index(['model','strategy'])[['python_train_seconds','spark_train_seconds']].plot.bar(figsize=(12,5))
    ax.set_ylabel('Fit seconds including attempts')
    ax.set_title(label)
    fig=ax.get_figure(); fig.tight_layout()
    fig.savefig(OUT/(label+'_fit_time.png'),dpi=150)
    plt.show(); plt.close(fig)
print('SAVED:',OUT)
print('88 original configurations unchanged. 11 supplementary Python fits. Test NOT read.')
