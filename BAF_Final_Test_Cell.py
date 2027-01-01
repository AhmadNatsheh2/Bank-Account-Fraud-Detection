from pathlib import Path
import os, sys, subprocess, signal, time, json
import pandas as pd
import numpy as np

# 1. Verify frozen choices before opening Test.
assert ROOT.name == 'b4f2d4bd809d0e5b'
assert ready('selection') and ready('rf_selection')
assert sha256(WORKER) == load_json(ROOT/'worker_sha256.json')['sha256']
B = ROOT/'controlled_benchmark_v1'
selected = load_json(ROOT/'selection/decision.json')['selected']
rf_selected = load_json(ROOT/'rf_selection/decision.json')['selected']
original_selected = selected + rf_selected
matched_selected = load_json(B/'matched_selection_before_test.json')['selected']
assert len(selected)==16 and len(rf_selected)==8 and len(matched_selected)==24
def model_key(r):
    return (r['engine'],r['model'],r['strategy'])
assert {model_key(r) for r in original_selected} == {model_key(r) for r in matched_selected}
assert len({model_key(r) for r in matched_selected}) == 24
for r in original_selected + matched_selected:
    assert r['status']=='accepted' and ready(r['trial'])
    assert read_trial(r['trial']) == r
    assert 0 <= float(r['threshold']) <= 1
orig = {model_key(r):r for r in original_selected}
matched = {model_key(r):r for r in matched_selected}
benchmark_plan = load_json(B/'plan.json')
assert len(benchmark_plan)==12
for pair in benchmark_plan:
    m,s=pair['model'],pair['strategy']
    assert matched['python',m,s]['trial']==pair['python_matched']
    assert matched['spark',m,s]['trial']==pair['spark_reference']
    assert matched['python',m,s]['params']==pair['python_params']
    assert matched['spark',m,s]['params']==pair['spark_params']
for r in matched_selected:
    if r['engine']=='spark':
        assert r == orig[model_key(r)], 'Spark reference mismatch'

# 2. Original 24 evaluations (existing verified workers; no fit).
for phase in ['test','rf_test']:
    for engine in ['python','spark']:
        run_worker(engine,phase)

# 3. Matched Python: 12 extra evaluations, no fit.
# Use the unchanged worker's test routine and exact saved model/threshold.
runner = Path('/content/baf_matched_test_runner.py')
runner.write_text(r"""
import sys, runpy, gc, json
from pathlib import Path
import pandas as pd
worker, root = sys.argv[1:]
sys.argv = [worker,root,'python','matched_test']
g = runpy.run_path(worker,run_name='matched_test_import')['run_test'].__globals__
root = Path(root)
rows = g['load_json'](root/'controlled_benchmark_v1/matched_selection_before_test.json')['selected']
g['test_name'] = lambda r: 'controlled_benchmark_v1/test/python_'+r['model']+'_'+r['strategy']
for model in ['LR','DT','RF']:
    group = [r for r in rows if r['model']==model and r['engine']=='python']
    assert len(group)==4
    if all(g['ready'](g['test_name'](r)) for r in group):
        print('REUSE verified Test:',model,flush=True)
        continue
    t = g['time'].perf_counter()
    test = pd.read_parquet(g['local_path'](g['model_stage']('encoded_test',model)))
    X = test[g['FCOLS']].to_numpy()
    load_seconds = g['time'].perf_counter()-t
    assert len(test)==96843 and int(test.label.sum())==1428 and test.row_id.is_unique
    for r in group:
        name = g['test_name'](r)
        if g['ready'](name): continue
        assert g['ready'](r['trial']) and g['read_trial'](r['trial'])==r
        d = g['start'](name)
        t = g['time'].perf_counter()
        fitted = g['joblib'].load(root/r['trial']/'model.joblib')
        model_load = g['time'].perf_counter()-t
        with g['threadpool_limits'](limits=g['THREADS']):
            with g['measure']() as pred:
                p = fitted.predict_proba(X)[:,1]
        vp = pd.DataFrame({'row_id':test.row_id,'label':test.label,'probability':p})
        g['save_test'](d,r,vp,pred,load_seconds,model_load)
        del fitted,vp
        gc.collect()
    del test,X
    gc.collect()
print('MATCHED TEST COMPLETE',flush=True)
""",encoding='utf-8')

env = os.environ.copy()
env.update(BAF_SESSION_ID=str(SESSION_ID), BAF_LOCAL_DATA=str(LOCAL_DATA),
           PYTHONUNBUFFERED='1', SPARK_LOCAL_IP='127.0.0.1',
           OMP_NUM_THREADS=str(THREADS), OPENBLAS_NUM_THREADS=str(THREADS),
           MKL_NUM_THREADS=str(THREADS))

with subprocess.Popen([sys.executable,'-u',str(runner),str(WORKER),str(ROOT)],
                      env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                      text=True,bufsize=1,start_new_session=True) as proc:
    try:
        for line in proc.stdout: print(line,end='',flush=True)
        rc=proc.wait()
    except BaseException:
        try:
            os.killpg(proc.pid,signal.SIGTERM)
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL); proc.wait()
        except ProcessLookupError: pass
        raise
assert rc==0, 'Resume this cell only — completed evaluations are saved.'

# 4. Collect both comparisons; Spark Test is reused, not repeated.
def original_path(r):
    return ('rf_test/' if r['model']=='RF' else 'test/')+r['trial'].split('/')[-1]
def matched_path(r):
    return original_path(r) if r['engine']=='spark' else (
        'controlled_benchmark_v1/test/python_'+r['model']+'_'+r['strategy'])

def collect_test(rows,path_function):
    results=[]
    reference=None
    for r in rows:
        name=path_function(r)
        assert ready(name),name
        v=load_json(ROOT/name/'result.json')
        assert all(v[k]==value for k,value in r.items())
        ids=pd.read_parquet(ROOT/name/'predictions.parquet',columns=['row_id','label']).sort_values('row_id').reset_index(drop=True)
        assert len(ids)==96843 and ids.label.sum()==1428 and ids.row_id.is_unique
        if reference is None: reference=ids
        else: assert np.array_equal(ids.row_id,reference.row_id) and np.array_equal(ids.label,reference.label)
        results.append(v)
    return pd.DataFrame(results), reference

original_test, ref1 = collect_test(original_selected,original_path)
matched_test, ref2 = collect_test(matched_selected,matched_path)
assert np.array_equal(ref1.row_id,ref2.row_id) and np.array_equal(ref1.label,ref2.label)
assert len(original_test)==len(matched_test)==24
assert len(set(map(original_path,original_selected))|set(map(matched_path,matched_selected)))==36

def pair_results(df):
    table=[]
    for (model,strategy),grp in df.groupby(['model','strategy']):
        a=grp[grp.engine=='python'].iloc[0]
        b=grp[grp.engine=='spark'].iloc[0]
        same_train=a.hardware==b.hardware
        same_test=a.test_hardware==b.test_hardware
        row=dict(model=model,strategy=strategy,same_train_session=same_train,
                 same_test_session=same_test,
                 python_fit_speedup=b.train_seconds/a.train_seconds if same_train else None,
                 python_prediction_speedup=b.test_prediction_seconds/a.test_prediction_seconds if same_test else None)
        for k in ['test_AP','test_F1','test_F1_at_05','test_ROC_AUC','test_precision','test_recall','test_FPR','test_MCC','test_TN','test_FP','test_FN','test_TP','threshold','train_seconds','test_prediction_seconds','test_peak_rss_mb']:
            row['python_'+k]=a[k]; row['spark_'+k]=b[k]
        table.append(row)
    return pd.DataFrame(table)

original_pairs=pair_results(original_test)
matched_pairs=pair_results(matched_test)
report='controlled_benchmark_v1/final_report'
if not ready(report):
    d=start(report)
    original_test.to_csv(d/'original_test_results.csv',index=False)
    matched_test.to_csv(d/'matched_test_results.csv',index=False)
    original_pairs.to_csv(d/'original_test_comparison.csv',index=False)
    matched_pairs.to_csv(d/'matched_test_comparison.csv',index=False)
    write_json(d/'summary.json',{'test_rows':96843,'test_fraud':1428,'unique_evaluations':36,'original_results':24,'matched_results':24,'shared_spark_results':12,'new_fits':0})
    finish(report)

show=['engine','model','strategy','test_AP','test_F1','test_precision','test_recall','test_ROC_AUC','test_FPR','threshold','train_seconds','test_prediction_seconds']
print('ORIGINAL OPTIMIZED TEST')
display(original_test[show])
print('CONTROLLED MATCHED TEST')
display(matched_test[show])
print('SAVED:',ROOT/report,'| 36 unique evaluations | 0 new fits')
