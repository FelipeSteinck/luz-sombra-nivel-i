import zipfile
import cv2 as cv
import numpy as np
from fastapi.testclient import TestClient
from webapp import app
from luzsombra.public_benchmark import read_pairs,rank_names


def test_public_import_preserves_official_split_and_fixed_mask_threshold(tmp_path):
    path=tmp_path/'fixture.zip'
    with zipfile.ZipFile(path,'w') as z:
        z.writestr('SBU-shadow/README','Fixture própria; não é uma cópia do SBU.')
        for prefix,count,offset in [('SBUTrain4KRecoveredSmall',4,0),('SBU-Test',2,10)]:
            for i in range(count):
                image=np.full((20,30,3),40+i+offset,np.uint8)
                mask=np.tile(np.array([0,127,128,255,0]*6,np.uint8),(20,1))
                for folder,a in [('ShadowImages',image),('ShadowMasks',mask)]:
                    z.writestr(f'SBU-shadow/{prefix}/{folder}/image{i}.png',cv.imencode('.png',a)[1].tobytes())
    rows,provenance,counts,_=read_pairs(path,2,2,2)
    assert counts=={'train':4,'test':2}
    assert [r['split'] for r in rows]==['train','train','validation','validation','test','test']
    assert all(p['official_split']=='train' for p in provenance[:4])
    assert all(p['official_split']=='test' for p in provenance[4:])
    assert np.unique(rows[0]['mask']).tolist()==[0,255]
    assert rows[0]['mask'][0,:4].tolist()==[0,0,255,255]
    assert all(p['mask_intermediate_pixels_before_binarization']==240 for p in provenance)
    assert rank_names(['b.jpg','a.jpg'])==rank_names(['a.jpg','b.jpg'])


def test_evaluation_dataset_whitelist():
    assert TestClient(app).get('/api/evaluation?dataset=../../private').status_code==400
