import json
import numpy as np
import pytest
from luzsombra.core import Config,FEATURE_NAMES,analyze
from luzsombra.demo import demo_rows
from luzsombra.learning import fit_model,predict,validate_splits,sample_training,train_experiment


@pytest.mark.parametrize('kind',['centroid','knn','lda','nb'])
def test_numeric_export_matches_estimator(kind):
    rng=np.random.default_rng(43);X=rng.normal(size=(120,5));y=(X[:,0]+.2*X[:,2]>0).astype(int)
    model,estimator,scaler=fit_model(kind,X,y,Config())
    restored=json.loads(json.dumps(model))
    new=rng.normal(size=(33,5))
    assert np.array_equal(predict(restored,new),estimator.predict(scaler.transform(new)))


def test_groups_cannot_cross_splits():
    rows=demo_rows();rows[-1]['group']=rows[0]['group']
    with pytest.raises(ValueError,match='Vazamento'): validate_splits(rows)


def test_identical_images_cannot_cross_splits_even_with_other_group():
    rows=demo_rows();rows[-1]['image']=rows[0]['image'].copy()
    with pytest.raises(ValueError,match='imagem idêntica'): validate_splits(rows)


def test_reserved_labels_do_not_change_fitted_parameters():
    rows=demo_rows();X,y=sample_training(rows,Config())
    before,_,_=fit_model('lda',X,y,Config())
    for r in rows:
        if r['split']=='test': r['mask']=255-r['mask']
    X2,y2=sample_training(rows,Config())
    after,_,_=fit_model('lda',X2,y2,Config())
    assert np.array_equal(X,X2) and np.array_equal(y,y2)
    assert before==after


def test_model_uses_training_preprocessing():
    rows=demo_rows();X,y=sample_training(rows,Config());m,_,_=fit_model('lda',X,y,Config())
    a,_=analyze(rows[0]['image'],Config(method='lda'),m)
    b,_=analyze(rows[0]['image'],Config(method='lda',gamma=3,contrast='clahe'),m)
    assert a['segmentation']==b['segmentation']
    assert b['config_effective']['gamma']==1


def test_training_experiment_is_reproducible_and_held_out(tmp_path):
    report=train_experiment(demo_rows(),tmp_path)
    assert report['data_type']=='synthetic'
    assert len([r for r in report['splits'] if r['split']=='test'])==4
    assert set(report['test'])=={'centroid','knn','lda','nb','otsu','adaptive','manual'}
    assert all(0<=v['macro_f1']<=1 for v in report['test'].values())
    assert report['test']['lda']['macro_f1']>.9
