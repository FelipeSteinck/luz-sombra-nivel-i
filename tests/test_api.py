import io,json,zipfile
import cv2 as cv
from fastapi.testclient import TestClient
from webapp import app
from luzsombra.demo import scene

client=TestClient(app)
def encoded(a): return cv.imencode('.png',a)[1].tobytes()


def test_api_analysis_and_export_keep_provenance():
    image,mask,_=scene(107)
    files={'image':('scene.png',encoded(image),'image/png'),'reference':('mask.png',encoded(mask),'image/png')}
    data={'settings':'{}','data_type':'synthetic','session':'SYN-TEST'}
    r=client.post('/api/analyze',files=files,data=data)
    assert r.status_code==200
    body=r.json();assert body['report']['data_type_declared']=='synthetic'
    assert 'evaluation' in body['report'] and len(body['images'])==11
    z=client.post('/api/export',files=files,data=data)
    assert z.status_code==200
    with zipfile.ZipFile(io.BytesIO(z.content)) as archive:
        assert 'medidas.csv' in archive.namelist() and 'etapas/espectro.png' in archive.namelist()
        assert json.loads(archive.read('resultado.json'))['session']=='SYN-TEST'


def test_bad_inputs_return_actionable_errors():
    r=client.post('/api/analyze',files={'image':('bad.png',b'not an image','image/png')},data={'data_type':'real'})
    assert r.status_code==400
    img,_,_=scene(101)
    r=client.post('/api/analyze',files={'image':('a.png',encoded(img),'image/png')},data={'data_type':'real','settings':'{"roi":[0,0,2,1]}'})
    assert r.status_code==400


def test_dataset_export_checks_group_leakage_and_roundtrip():
    img,mask,_=scene(101)
    files=[('images',('a.png',encoded(img),'image/png')),('masks',('m.png',encoded(mask),'image/png'))]
    metadata=[{'id':'R01','group':'G1','split':'train'}]
    r=client.post('/api/dataset',files=files,data={'metadata':json.dumps(metadata)})
    assert r.status_code==200
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        m=json.loads(z.read('manifest.json'));assert m['data_type']=='real'
        assert m['scenes'][0]['mask']=='masks/R01.png'
    metadata.append({'id':'R02','group':'G1','split':'test'})
    r=client.post('/api/dataset',files=files*2,data={'metadata':json.dumps(metadata)})
    assert r.status_code==400


def test_source_required_and_camera_not_auto_started():
    assert client.get('/').status_code==200
    js=client.get('/static/app.js').text
    assert 'audio:false' in js
    assert client.get('/api/demo?pattern=unknown').status_code==400
