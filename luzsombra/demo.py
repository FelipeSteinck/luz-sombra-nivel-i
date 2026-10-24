"""Cenas artificiais com verdade geométrica e penumbra excluída, sem fotos experimentais fictícias."""
from pathlib import Path
import argparse,json
import cv2 as cv
import numpy as np
from .core import Config,decode_image
from .learning import train_experiment


def scene(seed=1,pattern=None):
    rng=np.random.default_rng(seed);h,w=144,216
    y,x=np.mgrid[:h,:w];kind=pattern or ['faixas','blocos','circular'][seed%3]
    angle=float(rng.uniform(-.5,.5))
    if kind=='faixas':
        period=float(rng.uniform(25,45));mask=((x*np.cos(angle)+y*np.sin(angle)+rng.uniform(0,period))%period<period*.43)
    elif kind=='blocos':
        mask=np.zeros((h,w),np.uint8)
        for _ in range(4):
            a,b=int(rng.integers(0,w-40)),int(rng.integers(0,h-30))
            cv.rectangle(mask,(a,b),(min(w-1,a+int(rng.integers(25,70))),min(h-1,b+int(rng.integers(20,55)))),1,-1)
        mask=mask.astype(bool)
    else: mask=((x-w*.5)**2/(w*.34)**2+(y-h*.52)**2/(h*.36)**2)<1
    hard=mask.astype(np.uint8)*255
    penumbra=cv.GaussianBlur(mask.astype(np.float32),(7,7),1.5)
    shade=float(rng.uniform(.14,.33));light=float(rng.uniform(.66,.9))
    signal=light-(light-shade)*penumbra
    signal+=.07*(x/w-.5)+.04*(y/h-.5)+rng.normal(0,.018,(h,w))
    gray=np.round(np.clip(signal,0,1)*255).astype(np.uint8)
    image=np.stack([np.clip(gray.astype(int)+s,0,255).astype(np.uint8) for s in [-3,0,2]],axis=-1)
    edge=cv.morphologyEx(hard,cv.MORPH_GRADIENT,np.ones((5,5),np.uint8))>0
    truth=hard.copy();truth[edge]=128
    return image,truth,{'data_type':'synthetic','seed':seed,'pattern':kind,'reference':'Geometria gerada; penumbra excluída (128). Não é captura real.'}


def demo_rows():
    rows=[]
    for i in range(18):
        image,mask,metadata=scene(100+i)
        split='train' if i<10 else ('validation' if i<14 else 'test')
        rows.append({'id':f'SYN{i+1:02}','group':f'SYN{i+1:02}','split':split,'image':image,'mask':mask,'metadata':metadata})
    return rows


def load_manifest(path):
    path=Path(path).resolve();manifest=json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('data_type')!='real': raise ValueError('Manifesto real requer data_type=real.')
    result=[]
    for row in manifest['scenes']:
        image_path=(path.parent/row['image']).resolve();mask_path=(path.parent/row['mask']).resolve()
        if not image_path.is_relative_to(path.parent) or not mask_path.is_relative_to(path.parent):
            raise ValueError('Arquivos devem estar dentro da pasta do manifesto.')
        image=decode_image(image_path.read_bytes());mask=decode_image(mask_path.read_bytes(),True)
        if mask.shape!=image.shape[:2] or not np.isin(mask,[0,128,255]).all():
            raise ValueError('Máscara inválida: use PNG 0/128/255 com dimensão igual à imagem.')
        result.append({**row,'image':image,'mask':mask})
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--manifest');parser.add_argument('--output')
    args=parser.parse_args();real=bool(args.manifest)
    rows=load_manifest(args.manifest) if real else demo_rows()
    out=args.output or ('models/real' if real else 'models/demo')
    report=train_experiment(rows,out,data_type='real' if real else 'synthetic')
    print(json.dumps({'data_type':report['data_type'],'training_pixels':report['training_pixels'],
                     'test_macro_f1':{k:round(v['macro_f1'],4) for k,v in report['test'].items()},'output':out},ensure_ascii=False))


if __name__=='__main__': main()
