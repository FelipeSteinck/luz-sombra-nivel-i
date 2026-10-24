"""Piloto SBU reproduzível. Fotos externas ficam em data/, fora do Git."""
from pathlib import Path
from urllib.request import urlopen
import argparse, hashlib, json, shutil, zipfile
import cv2 as cv
import numpy as np
from .core import Config, decode_image
from .learning import train_experiment

SOURCE = 'https://www3.cs.stonybrook.edu/~cvl/content/datasets/shadow_db/SBU-shadow.zip'
PAGE = 'https://www3.cs.stonybrook.edu/~minhhoai/projects/shadow.html'
SEED = 20261022


def rank_names(names):
    return sorted(names, key=lambda n: hashlib.sha256(f'{SEED}:{Path(n).stem}'.encode()).hexdigest())


def read_pairs(archive, ntrain=80, nvalidation=20, ntest=80):
    """Divisão oficial preservada; validação retirada somente do treino oficial."""
    rows=[]; provenance=[]; hashes={}
    with zipfile.ZipFile(archive) as z:
        names=set(z.namelist())
        bases={'train':'SBU-shadow/SBUTrain4KRecoveredSmall/', 'test':'SBU-shadow/SBU-Test/'}
        counts={}
        for source_split,base in bases.items():
            images=rank_names([n for n in names if n.startswith(base+'ShadowImages/') and n.lower().endswith(('.jpg','.png'))])
            counts[source_split]=len(images)
            target=ntrain+nvalidation if source_split=='train' else ntest
            accepted=0
            for name in images:
                if accepted>=target: break
                mask_name=base+'ShadowMasks/'+Path(name).stem+'.png'
                if mask_name not in names: raise ValueError('Máscara ausente: '+mask_name)
                image_bytes=z.read(name); mask_bytes=z.read(mask_name)
                image=decode_image(image_bytes); mask=decode_image(mask_bytes,True)
                if image.shape[:2]!=mask.shape: raise ValueError('Par desalinhado: '+name)
                nonbinary=int(np.sum((mask!=0)&(mask!=255)))
                mask=np.where(mask>=128,255,0).astype(np.uint8)
                digest=hashlib.sha256(image.tobytes()).hexdigest()
                if digest in hashes: raise ValueError('Imagem idêntica encontrada: '+name+' e '+hashes[digest])
                hashes[digest]=name
                split=('train' if accepted<ntrain else 'validation') if source_split=='train' else 'test'
                row_id='SBU_'+Path(name).stem
                rows.append({'id':row_id,'group':row_id,'split':split,'image':image,'mask':mask})
                provenance.append({'id':row_id,'group':row_id,'split':split,'official_split':source_split,
                                   'image_member':name,'mask_member':mask_name,
                                   'mask_intermediate_pixels_before_binarization':nonbinary,
                                   'image_sha256':hashlib.sha256(image_bytes).hexdigest(),
                                   'mask_sha256':hashlib.sha256(mask_bytes).hexdigest()})
                accepted+=1
            if accepted!=target: raise ValueError('Quantidade de pares insuficiente.')
        license_text=z.read('SBU-shadow/README').decode('utf-8')
    return rows,provenance,counts,license_text


def run(archive, output='evidence/sbu'):
    archive=Path(archive);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    rows,provenance,counts,license_text=read_pairs(archive)
    protocol={'dataset':'SBU Shadow - piloto, não benchmark completo','seed_selection':SEED,
              'selection':'Ordem SHA256(seed:stem); 80 treino + 20 validação do treino oficial; 80 teste oficial.',
              'source_url':SOURCE,'source_page':PAGE,'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
              'available_images':counts,'preprocessing':Config().as_dict(),
              'group_limitation':'Grupo = imagem. Duplicatas exatas verificadas; não há metadados de sessão, nem garantia de independência entre cenas visualmente semelhantes.',
              'mask_policy':'Máscaras externas convertidas por limiar fixo >=128 para sombra; sem excluir penumbra nem corrigir rótulos após ver resultados.',
              'selection_before_results':True,'files':provenance}
    # Registrar amostra e parâmetros antes de qualquer ajuste de modelo.
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'SBU_README.txt').write_text(license_text,encoding='utf-8')
    print('Protocolo fixado: 80/20/80 imagens; iniciando treino.',flush=True)
    report=train_experiment(rows,'models/public_sbu',data_type='real')
    report.update(dataset='SBU - fotografias externas',protocol=protocol,
                  limitations='Piloto de 80 imagens do teste oficial, sem alegação de resultado no SBU completo. Intensidade e textura confundem sombra com material escuro. Não valida bancada agrivoltaica, irradiância ou agricultura.')
    rng=np.random.default_rng(SEED)
    for kind,metrics in report['test'].items():
        scores=np.array([r['macro_f1'] for r in metrics['per_scene']])
        means=scores[rng.integers(0,len(scores),(2000,len(scores)))].mean(axis=1)
        metrics['macro_f1_bootstrap_image_95']=np.quantile(means,[.025,.975]).tolist()
        metrics['ber_percent']=100*(1-metrics['balanced_accuracy'])
    (out/'evaluation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    (out/'models').mkdir(exist_ok=True)
    for kind in ['centroid','knn','lda','nb']:
        path=Path('models/public_sbu')/f'{kind}.json';model=json.loads(path.read_text(encoding='utf-8'))
        model.update(name=model['name'].replace('DADOS REAIS','SBU · PILOTO EXTERNO'),dataset='SBU',protocol_seed=SEED)
        path.write_text(json.dumps(model,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        shutil.copyfile(path,out/'models'/path.name)
    print(json.dumps({k:round(v['macro_f1'],4) for k,v in report['test'].items()}),flush=True)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',default='data/external/SBU-shadow.zip');p.add_argument('--download',action='store_true')
    args=p.parse_args();archive=Path(args.archive)
    if not archive.exists():
        if not args.download: p.error('Baixe o arquivo oficial ou use --download (aproximadamente 300 MB).')
        archive.parent.mkdir(parents=True,exist_ok=True)
        with urlopen(SOURCE,timeout=60) as response,archive.open('wb') as f: shutil.copyfileobj(response,f)
    run(archive)


if __name__=='__main__': main()
