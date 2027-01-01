# Code review — original notebook excerpts

The snippets below are copied directly from the [published notebook](../BAF_Final_Integrated_LR_DT_RF.ipynb), not newly written model code. This is a reading guide, not an executable script. The section names and within-cell line numbers refer to the notebook, so they remain useful when GitHub hides notebook line numbers. The original notebook and results are unchanged.

## Index

- [LR hyperparameters](#lr-hyperparameters)
- [DT hyperparameters](#dt-hyperparameters)
- [Python model definitions](#python-models)
- [Spark model definitions](#spark-models)
- [Model selection](#model-selection)
- [Threshold selection](#threshold-selection)
- [Matched settings](#matched-settings)
- [RF tree count](#rf-tree-count)
- [LR convergence](#lr-convergence)

## LR hyperparameters

Section 2 — إعدادات التجارب. Code-only cell 2. The original eight values per engine and fixed iteration cap/tolerance.

**Notebook cell 5 (counting Markdown and code), lines 27–30 within the cell.**

```python
LR_GRID = {'python':[{'C':float(v)} for v in [1e-4,1e-3,1e-2,.1,1,10,100,1000]],
           'spark':[{'regParam':float(v)} for v in [1,.1,.01,.001,.0001,.00001,.000001,0]]}
DT_GRID = [dict(max_depth=d,min_samples_leaf=l) for l,d in product([5,20,50],[5,10,15,20])]
CAPS=[1000]; TOL=1e-4
```

## DT hyperparameters

Section 2 — إعدادات التجارب. Code-only cell 2. The 4 × 3 grid.

**Notebook cell 5 (counting Markdown and code), lines 29–29 within the cell.**

```python
DT_GRID = [dict(max_depth=d,min_samples_leaf=l) for l,d in product([5,20,50],[5,10,15,20])]
```

## Python models

Section 12 — ضبط النمو والتقارب. Code-only cell 14. This contains LR L2/LBFGS, RF sqrt/bootstrap/Gini and DT Gini/best splitter.

**Notebook cell 29 (counting Markdown and code), lines 43–46 within the cell.**

```python
def python_model(model,params,cap):
    if model=='LR': return LogisticRegression(**params,solver='lbfgs',penalty='l2',max_iter=cap,tol=TOL,random_state=SEED)
    if model=='RF': return RandomForestClassifier(**params,criterion='gini',max_features='sqrt',bootstrap=True,n_jobs=THREADS,random_state=SEED)
    return DecisionTreeClassifier(**params,splitter='best',max_features=None,criterion='gini',random_state=SEED)
```

## Spark models

Section 15 — تنفيذ Spark local. Code-only cell 17. This contains pure L2 in LR, RF sqrt/bootstrap and tree Gini/maxBins.

**Notebook cell 35 (counting Markdown and code), lines 20–25 within the cell.**

```python
def spark_model(model,params,strategy,cap):
    if model=='LR': est=SparkLR(**params,elasticNetParam=0.,maxIter=cap,tol=TOL,standardization=False,family='binomial')
    elif model=='RF': est=SparkRF(**params,impurity='gini',maxBins=32,featureSubsetStrategy='sqrt',bootstrap=True,subsamplingRate=1.,seed=SEED)
    else: est=SparkDT(**params,impurity='gini',maxBins=32,seed=SEED)
    if weighted(strategy): est=est.setWeightCol('sample_weight')
    return est
```

## Model selection

Section 11 — خطة التجارب والملفات المشتركة. Code-only cell 12. Grid parameter mapping and accepted model selection by validation AP.

**Notebook cell 25 (counting Markdown and code), lines 2–25 within the cell.**

```python
def baseline_plan(engine,model):
    if model=='LR':
        return [(trial_name(engine,model,'baseline',f'grid_{i:02d}'),'baseline','original',p,'grid',i+1)
                for i,p in enumerate(LR_GRID[engine])]
    rows=[]
    for i,p in enumerate(DT_GRID):
        params=p.copy() if engine=='python' else {
            'maxDepth':p['max_depth'],
            'minInstancesPerNode':p['min_samples_leaf']}
        rows.append((trial_name(engine,model,'baseline',f'grid_{i:02d}'),
                     'baseline','original',params,'grid',i+1))
    return rows

def read_trial(name): return load_json(ROOT/name/'result.json')
def best_baseline(engine,model):
    if model=='LR' and ready('lr_choice_'+engine):
        return read_trial(load_json(ROOT/('lr_choice_'+engine)/'decision.json')['baseline_trial'])
    rows=[]
    for name,*_ in baseline_plan(engine,model):
        assert ready(name),name
        r=read_trial(name)
        if r['status']=='accepted': rows.append(r)
    if not rows: raise RuntimeError(f'No accepted baseline {engine}/{model}')
    return sorted(rows,key=lambda r:(-r['validation_AP'],r['trial']))[0]
```

## Threshold selection

تدريب النماذج — شرح مبسط. Code-only cell 13. Maximize fraud-class F1 on validation, break ties by higher threshold.

**Notebook cell 27 (counting Markdown and code), lines 123–129 within the cell.**

```python
def threshold_search(y,p):
    precision,recall,thresholds=precision_recall_curve(y,p,drop_intermediate=False)
    precision,recall=precision[:-1],recall[:-1]
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros_like(precision),where=(precision+recall)>0)
    table=pd.DataFrame({'threshold':thresholds,'precision':precision,'recall':recall,'F1':f1})
    best=table.sort_values(['F1','threshold'],ascending=[False,False]).iloc[0]
    return float(best.threshold),table
```

## Matched settings

Section 3 — Build a fixed reference-based plan (no new Grid Search), in the [actual controlled benchmark Python script](../BAF_Controlled_Benchmark_Cell.py#L113-L140). It computes the effective L2 relation and matches tree depth and minimum leaf settings.

```python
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
```

## RF tree count

Section 16 — Test / worker definitions. Code-only cell 18; execution for RF search is in Section 21A. This transfers the chosen DT depth/leaf, evaluates tree counts and selects highest validation AP.

**Notebook cell 37 (counting Markdown and code), lines 136–158 within the cell.**

```python
    # Transfer depth and min leaf from the best DT within the SAME engine.
    # RF independently tunes the number of trees; transferred parameters are not optimality claims.
    dt=best_baseline(ENGINE,'DT')
    depth_leaf=dt['params'].copy()
    key=load_json(ROOT/'smote_selection/decision.json')['winner']
    validation_path=local_path('encoded_validation')
    if ENGINE=='python':
        validation=pd.read_parquet(validation_path); Xv=validation[FCOLS].to_numpy(); yv=validation.label.to_numpy()
        def call(row): python_trial(row[0],'RF',*row[1:],validation,Xv,yv)
    else:
        sv,nv=spark_data(validation_path)
        def call(row): spark_trial(row[0],'RF',*row[1:],sv,nv)
    try:
        candidates=[]
        for i,count in enumerate(CONFIG['rf_trees'],1):
            p={**depth_leaf,('n_estimators' if ENGINE=='python' else 'numTrees'):count}
            name=f'rf_trials/{ENGINE}_RF_baseline_trees_{count}'
            call((name,'baseline','original',p,'tree_count_grid',i))
            candidates.append(read_trial(name))
        good=[r for r in candidates if r['status']=='accepted']
        assert good,'No accepted RF baseline'
        best=sorted(good,key=lambda r:(-r['validation_AP'],r['trial']))[0]
        selected=[best]
```

## LR convergence

Section 12 — ضبط النمو والتقارب. Code-only cell 14. Convergence checks and tree diagnostics.

**Notebook cell 29 (counting Markdown and code), lines 23–41 within the cell.**

```python
def python_check(fitted,cap,caught):
    if cap is None:
        if hasattr(fitted,'estimators_'):
            return True,{'criterion':'pre-pruning','trees':len(fitted.estimators_),'max_actual_depth':max(int(t.get_depth()) for t in fitted.estimators_)}
        return True,{'criterion':'pre-pruning','actual_depth':int(fitted.get_depth()),'leaves':int(fitted.get_n_leaves())}
    messages=[str(w.message) for w in caught if issubclass(w.category,ConvergenceWarning)]
    n=int(np.max(fitted.n_iter_)); finite=bool(np.isfinite(fitted.coef_).all() and np.isfinite(fitted.intercept_).all())
    return not messages and n<cap and finite,{'criterion':'no ConvergenceWarning; iterations below cap; finite coefficients','iterations':n,'warnings':messages,'finite':finite}

def spark_check(fitted,cap,caught):
    if cap is None:
        if hasattr(fitted,'trees'):
            return True,{'criterion':'pre-pruning','trees':len(fitted.trees),'max_actual_depth':max(int(t.depth) for t in fitted.trees)}
        return True,{'criterion':'pre-pruning','actual_depth':int(fitted.depth),'nodes':int(fitted.numNodes)}
    # Spark summary exposes termination iterations and objective, not a convergence flag.
    summary=fitted.summary; n=int(summary.totalIterations); h=np.asarray(summary.objectiveHistory,dtype=float)
    finite=bool(len(h)>0 and np.isfinite(h).all() and np.isfinite(fitted.coefficients.toArray()).all() and np.isfinite(fitted.intercept))
    decreasing=bool(finite and h[-1]<=h[0]+1e-10*max(1.,abs(h[0])))
    return finite and decreasing and n<cap,{'criterion':'Spark termination proxy: below cap; finite non-increased objective and coefficients','iterations':n,'objective_history':h.tolist() if finite else [],'last_objective_delta':float(abs(h[-1]-h[-2])) if finite and len(h)>1 else None,'finite':finite,'objective_nonincreased':decreasing}
```


