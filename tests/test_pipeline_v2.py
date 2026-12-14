import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from battery_prediction.data.generator import generate
from battery_prediction.models.training import train,evaluate,split_groups
from battery_prediction.api.app import create_app

@pytest.fixture(scope='module')
def artifacts(tmp_path_factory):
    root=tmp_path_factory.mktemp('pipeline')
    data=root/'telemetry.csv'; models=root/'models'
    generate(600,data,123)
    meta=train(data,models,42)
    return root,data,models,meta

def test_generator_reproducible_and_physical():
    a=generate(350,None,123); b=generate(350,None,123)
    pd.testing.assert_frame_equal(a,b)
    assert (a.power>=0).all() and a.soc.between(0,1).all()
    for _,g in a.groupby('cycle_id'):
        np.testing.assert_allclose(np.diff(g.soc),-g.current.to_numpy()[:-1]*1000/60/3000,atol=1e-10)
    np.testing.assert_allclose(a.minutes_left,a.soc*a.capacity_mah/(a.current*1000)*60)

def test_split_disjoint():
    df=generate(600,None,42); tr,te=split_groups(df)
    assert not set(df.iloc[tr].cycle_id)&set(df.iloc[te].cycle_id)
    assert len(tr)+len(te)==len(df)

def test_artifacts_and_selection(artifacts):
    _,_,models,meta=artifacts
    assert not set(meta['train_groups'])&set(meta['test_groups'])
    for target,entry in meta['targets'].items():
        assert len(entry['candidates'])==3
        assert entry['best']==min(entry['candidates'],key=lambda k:entry['candidates'][k]['cv_rmse'])
        for name,record in entry['candidates'].items():
            assert record['file']==f'{name}_{target}.joblib'
            assert (models/record['file']).exists()

def test_evaluation_and_changed_dataset(artifacts):
    root,data,models,_=artifacts
    metrics=evaluate(data,models,root/'metrics.csv')
    assert len(metrics)==8 and metrics.selected.sum()==2
    assert np.isfinite(metrics[['mae','rmse','r2']]).all().all()
    assert metrics.loc[(metrics.target=='minutes_left')&(metrics.model=='physics'),'rmse'].iloc[0]<1e-8
    changed=root/'changed.csv'; changed.write_bytes(data.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='Dataset differs'):
        evaluate(changed,models,root/'bad.csv')

def test_api(artifacts):
    _,_,models,meta=artifacts
    client=TestClient(create_app(models))
    assert client.get('/health').status_code==200
    sample={'voltage':3.7,'current':.9,'temperature':25,'load_state':'medium','soc':.5}
    response=client.post('/predict',json=sample)
    assert response.status_code==200,response.text
    result=response.json(); assert result['predicted_power']>=0 and result['predicted_remaining_minutes']>=0
    assert result['models']=={k:v['best'] for k,v in meta['targets'].items()}
    assert client.post('/predict',json={**sample,'soc':0}).json()['predicted_remaining_minutes']==0
    assert client.post('/predict',json={**sample,'soc':1.1}).status_code==422
    assert client.post('/predict',json={**sample,'capacity_mah':5000}).status_code==422
    assert client.post('/predict',json={k:v for k,v in sample.items() if k!='soc'}).status_code==422

def test_missing_models(tmp_path):
    client=TestClient(create_app(tmp_path))
    assert client.get('/').status_code==200
    assert client.get('/health').status_code==503
