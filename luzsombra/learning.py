"""Treino agrupado e inferência com JSON numérico, sem desserializar pickle."""
import json,hashlib,platform
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestCentroid,KNeighborsClassifier,KDTree
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from .core import Config,FEATURE_NAMES,prepare,features,compare_masks,crop_resample


def fit_model(kind,X,y,config,data_type='synthetic',neighbors=7):
    if set(np.unique(y))!={0,1}: raise ValueError('Treinamento requer iluminado e sombra.')
    scaler=StandardScaler().fit(X); z=scaler.transform(X)
    factories={'centroid':lambda:NearestCentroid(),
               'knn':lambda:KNeighborsClassifier(n_neighbors=min(neighbors,len(y)),weights='distance'),
               'lda':lambda:LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'),
               'nb':lambda:GaussianNB(var_smoothing=1e-6)}
    if kind not in factories: raise ValueError('Modelo desconhecido.')
    estimator=factories[kind]().fit(z,y)
    names={'centroid':'Centroide mais próximo','knn':'kNN ponderado','lda':'LDA · discriminação linear','nb':'Naive Bayes gaussiano'}
    d={'schema':1,'kind':kind,'data_type':data_type,'name':names[kind]+(' · DEMO SINTÉTICA' if data_type=='synthetic' else ' · DADOS REAIS'),
       'features':FEATURE_NAMES,'preprocessing':config.as_dict(),'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),
       'classes':[0,1],'class_meaning':{'0':'iluminado','1':'sombra'},'neighbors':neighbors}
    if kind=='centroid': d['centroids']=estimator.centroids_.tolist()
    elif kind=='knn': d.update(samples=z.tolist(),labels=np.asarray(y,int).tolist())
    elif kind=='lda': d.update(coef=estimator.coef_.tolist(),intercept=estimator.intercept_.tolist())
    else: d.update(theta=estimator.theta_.tolist(),var=estimator.var_.tolist(),prior=estimator.class_prior_.tolist())
    return d,estimator,scaler


def predict(m,X):
    if m.get('schema')!=1 or m.get('features')!=FEATURE_NAMES: raise ValueError('Esquema de atributos incompatível.')
    z=(np.asarray(X)-np.asarray(m['mean']))/np.asarray(m['scale'])
    kind=m['kind']
    if kind=='centroid':
        centers=np.asarray(m['centroids']);return np.argmin(np.sum((z[:,None]-centers)**2,axis=2),axis=1)
    if kind=='lda': return ((z@np.asarray(m['coef']).T+np.asarray(m['intercept']))[:,0]>0).astype(int)
    if kind=='nb':
        var=np.asarray(m['var']);theta=np.asarray(m['theta'])
        score=-.5*np.sum(np.log(2*np.pi*var)+(z[:,None]-theta)**2/var,axis=2)+np.log(m['prior'])
        return np.argmax(score,axis=1)
    if kind!='knn': raise ValueError('Tipo de modelo inválido.')
    samples=np.asarray(m['samples']);labels=np.asarray(m['labels']);k=min(m['neighbors'],len(labels))
    result=[];tree=KDTree(samples)
    for block in np.array_split(z,max(1,int(np.ceil(len(z)/4096)))):
        d,idx=tree.query(block,k=k);zero=d<1e-7
        weight=1/np.maximum(d,1e-12)
        weight=np.where(zero.any(axis=1)[:,None],zero.astype(float),weight)
        votes=labels[idx];positive=np.sum(weight*votes,axis=1);total=np.sum(weight,axis=1)
        result.append((positive>total/2).astype(int))
    return np.concatenate(result)


def validate_splits(rows):
    if not rows: raise ValueError('Manifesto vazio.')
    group_splits={};seen=set();image_splits={}
    for r in rows:
        if r['split'] not in ('train','validation','test'): raise ValueError('Split inválido.')
        if not str(r['group']).strip(): raise ValueError('Informe grupo/sessão de aquisição.')
        if r['group'] in group_splits and group_splits[r['group']]!=r['split']:
            raise ValueError('Vazamento: grupo presente em mais de uma divisão.')
        group_splits[r['group']]=r['split']
        if r['id'] in seen: raise ValueError('ID duplicado.')
        seen.add(r['id'])
        if 'image' in r:
            digest=hashlib.sha256(np.ascontiguousarray(r['image']).tobytes()).hexdigest()
            if digest in image_splits and image_splits[digest]!=r['split']:
                raise ValueError('Vazamento: imagem idêntica em divisões diferentes.')
            image_splits[digest]=r['split']
    if set(group_splits.values())!={'train','validation','test'}: raise ValueError('Separe treino, validação e teste por grupo.')
    if any(sum(s==split for s in group_splits.values())<2 for split in ['train','validation','test']):
        raise ValueError('Use pelo menos dois grupos independentes por divisão.')


def sample_training(rows,config,seed=42,max_per_class=160):
    rng=np.random.default_rng(seed);allx=[];ally=[]
    for r in rows:
        if r['split']!='train': continue
        f=features(prepare(r['image'],config)['input']).reshape(-1,len(FEATURE_NAMES))
        label=crop_resample(r['mask'],config,mask=True).ravel()
        for value in [0,255]:
            idx=np.flatnonzero(label==value)
            if len(idx):
                use=rng.choice(idx,min(len(idx),max_per_class),replace=False)
                allx.append(f[use]);ally.append(np.full(len(use),int(value==255)))
    if not allx: raise ValueError('Sem pixels de treinamento válidos.')
    return np.concatenate(allx),np.concatenate(ally)


def evaluate(rows,model,config,split):
    from .core import analyze
    results=[]
    for r in rows:
        if r['split']!=split: continue
        prediction,_=analyze(r['image'],config,model,r['mask'])
        metrics=prediction['evaluation']
        results.append({'id':r['id'],'group':r['group'],**metrics})
    keys=['macro_f1','balanced_accuracy','iou_shadow']
    return {'per_scene':results,**{k:float(np.mean([r[k] for r in results])) for k in keys},
            'area_mae_pp':float(np.mean([abs(r['shadow_fraction_error_pp']) for r in results])),
            'aggregation':'Média por cena; pixels não são réplicas experimentais independentes.'}


def train_experiment(rows,out,config=None,data_type='synthetic'):
    validate_splits(rows);c=config or Config()
    if c.method not in ['otsu','manual','adaptive']: raise ValueError('Configuração base deve ser um método de limiarização.')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    X,y=sample_training(rows,c)
    models={};reports={};selection={}
    for kind in ['centroid','knn','lda','nb']:
        candidates=[]
        for k in ([3,7,15] if kind=='knn' else [7]):
            m,_,_=fit_model(kind,X,y,c,data_type,k)
            validation=evaluate(rows,m,c,'validation')
            candidates.append((validation['macro_f1'],k,m,validation))
        best=max(candidates,key=lambda item:(item[0],-item[1]))
        models[kind]=best[2]
        selection[kind]={'selected_neighbors':best[1] if kind=='knn' else None,
                         'validation':best[3],'candidates':[{'k':t[1],'validation_macro_f1':t[0]} for t in candidates]}
        (out/f'{kind}.json').write_text(json.dumps(best[2],ensure_ascii=False,allow_nan=False),encoding='utf-8')
    # O teste reservado é avaliado somente após concluir a seleção em validação.
    for kind,m in models.items(): reports[kind]=evaluate(rows,m,c,'test')
    for method in ['otsu','adaptive','manual']:
        base=Config.from_dict({**c.as_dict(),'method':method})
        reports[method]=evaluate(rows,None,base,'test')
    import sklearn,scipy,cv2
    report={'data_type':data_type,'schema':1,'seed':42,'config':c.as_dict(),'features':FEATURE_NAMES,
            'runtime':{'python':platform.python_version(),'numpy':np.__version__,'opencv':cv2.__version__,
                       'scikit_learn':sklearn.__version__,'scipy':scipy.__version__},
            'training_pixels':len(y),'splits':[{k:r[k] for k in ['id','group','split']} for r in rows],
            'selection':selection,'test':reports,
            'limitations':'Dados sintéticos verificam software; não medem desempenho de câmera, irradiância ou agricultura.' if data_type=='synthetic' else 'Validade limitada às capturas e condições rotuladas; não mede PAR/DLI.'}
    (out/'evaluation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    return report
