"""Servidor local/Codespaces. Imagens de análise ficam em memória, sem gravação automática."""
from pathlib import Path
from io import BytesIO,StringIO
import csv,json,time,zipfile
import re
from datetime import datetime,timezone
import cv2 as cv
import numpy as np
from fastapi import FastAPI,UploadFile,File,Form,HTTPException
from fastapi.responses import FileResponse,Response
from fastapi.staticfiles import StaticFiles
from luzsombra.core import Config,decode_image,png_data,analyze
from luzsombra.demo import scene

ROOT=Path(__file__).resolve().parent
app=FastAPI(title='Luz & Sombra · Nível I',version='0.1.0')
app.mount('/static',StaticFiles(directory=ROOT/'web'),name='static')


@app.get('/')
def index(): return FileResponse(ROOT/'web/index.html')


def models_available():
    models={}
    for category in ['demo','real','public_sbu']:
        for kind in ['centroid','knn','lda','nb']:
            p=ROOT/'models'/category/f'{kind}.json'
            if category=='public_sbu' and not p.exists(): p=ROOT/'evidence/sbu/models'/f'{kind}.json'
            if p.exists():
                m=json.loads(p.read_text(encoding='utf-8'))
                models[f'{category}_{kind}']=m
    return models


@app.get('/api/health')
def health():
    return {'status':'ok','version':'0.1.0','models':[{'id':key,'name':m['name'],'data_type':m['data_type'],'preprocessing':m['preprocessing']} for key,m in models_available().items()],
            'privacy':'Imagens analisadas somente em memória; exportação solicitada pelo usuário.'}


@app.get('/api/demo')
def demo(seed:int=103,pattern:str='faixas'):
    if pattern not in ['faixas','blocos','circular'] or seed<0 or seed>100000:
        raise HTTPException(400,'Padrão/semente inválidos.')
    img,mask,meta=scene(seed,pattern)
    return {'image':png_data(img),'mask':png_data(mask),'metadata':meta}


@app.get('/api/evaluation')
def evaluation(dataset:str='synthetic'):
    if dataset not in ['synthetic','sbu']: raise HTTPException(400,'Experimento desconhecido.')
    p=ROOT/('models/demo/evaluation.json' if dataset=='synthetic' else 'evidence/sbu/evaluation.json')
    if not p.exists(): raise HTTPException(404,'Execute python -m luzsombra.demo para gerar o experimento.')
    return json.loads(p.read_text(encoding='utf-8'))


async def process_upload(image,settings,reference,data_type,session,model_id):
    start=time.perf_counter()
    try:
        if data_type not in ['real','synthetic']: raise ValueError('Declare a origem dos dados.')
        c=Config.from_dict(json.loads(settings))
        img=decode_image(await image.read(12*1024*1024+1))
        truth=decode_image(await reference.read(12*1024*1024+1),True) if reference else None
        model=None
        if model_id:
            model=models_available().get(model_id)
            if model is None: raise ValueError('Modelo não disponível.')
            c=Config.from_dict({**c.as_dict(),'method':model['kind']})
        elif c.method in ['centroid','knn','lda','nb']:
            raise ValueError('Selecione um modelo treinado.')
        report,visuals=analyze(img,c,model,truth)
        report.update(data_type_declared=data_type,provenance='Origem declarada pelo usuário; não verificada automaticamente.',
                      session=str(session)[:80],timestamp_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_ms=round(1000*(time.perf_counter()-start),2))
        if model and model['data_type']=='synthetic' and data_type=='real':
            report['warnings'].append('Modelo treinado com dados artificiais aplicado a imagem declarada real: desempenho real não validado.')
        if model and model.get('dataset')=='SBU' and data_type=='real':
            report['warnings'].append('Classificador do piloto externo SBU; transferência para nova câmera ou bancada não validada.')
        return report,visuals
    except (ValueError,TypeError,KeyError,json.JSONDecodeError) as e:
        raise HTTPException(400,str(e)) from e
    except Exception as e:
        # Erros de codec/imagem não expõem caminhos ou traceback ao cliente.
        raise HTTPException(400,'Falha de leitura ou análise. Use PNG/JPEG 8 bits e confira os parâmetros.') from e


@app.post('/api/analyze')
async def analyze_endpoint(image:UploadFile=File(...),settings:str=Form('{}'),reference:UploadFile|None=File(None),
                           data_type:str=Form(...),session:str=Form('S01'),model_id:str=Form('')):
    report,visuals=await process_upload(image,settings,reference,data_type,session,model_id)
    return {'report':report,'images':{k:png_data(v) for k,v in visuals.items()}}


@app.post('/api/export')
async def export_endpoint(image:UploadFile=File(...),settings:str=Form('{}'),reference:UploadFile|None=File(None),
                          data_type:str=Form(...),session:str=Form('S01'),model_id:str=Form('')):
    report,visuals=await process_upload(image,settings,reference,data_type,session,model_id)
    stream=BytesIO()
    with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('resultado.json',json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
        table=StringIO();writer=csv.writer(table);writer.writerow(['campo','valor'])
        for section in ['resolution','raw_signal','segmentation','descriptors','evaluation']:
            for key,value in report.get(section,{}).items():
                if not isinstance(value,(list,dict)): writer.writerow([section+'.'+key,value])
        z.writestr('medidas.csv',table.getvalue())
        for key,img in visuals.items(): z.writestr('etapas/'+key+'.png',cv.imencode('.png',img)[1].tobytes())
        z.writestr('LEIA-ME.txt','Pixels de mascara: 255=sombra; 0=iluminado; 128=ignorar em referencias.\nAs imagens processadas nao sao medidas de PAR, DLI ou irradiancia. Consulte resultado.json para origem e configuracoes.\n')
    return Response(stream.getvalue(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="luz-sombra-resultados.zip"'})


@app.post('/api/dataset')
async def dataset_endpoint(metadata:str=Form(...),images:list[UploadFile]=File(...),masks:list[UploadFile]=File(...)):
    try:
        rows=json.loads(metadata)
        if not 1<=len(rows)<=30 or len(rows)!=len(images) or len(rows)!=len(masks):
            raise ValueError('Envie entre 1 e 30 pares com metadados correspondentes.')
        groups={};ids=set();manifest=[];stream=BytesIO();total=0
        with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:
            for r,img_file,mask_file in zip(rows,images,masks):
                identifier=r['id'];group=str(r['group']).strip();split=r['split']
                if not isinstance(identifier,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',identifier) or identifier in ids:
                    raise ValueError('IDs devem ser únicos e conter apenas letras, números, hífen e sublinhado.')
                ids.add(identifier)
                if not group or split not in ['train','validation','test']: raise ValueError('Grupo/divisão inválidos.')
                if group in groups and groups[group]!=split: raise ValueError('Grupo em mais de uma divisão.')
                groups[group]=split
                ib=await img_file.read(12*1024*1024+1);mb=await mask_file.read(12*1024*1024+1)
                total+=len(ib)+len(mb)
                if total>48*1024*1024: raise ValueError('Exporte lotes menores: limite total de 48 MB.')
                img=decode_image(ib);mask=decode_image(mb,True)
                if mask.shape!=img.shape[:2] or not np.isin(mask,[0,128,255]).all():
                    raise ValueError('Confira dimensão e valores 0/128/255 da referência.')
                if np.all(mask==128): raise ValueError('Pinte ao menos uma região conhecida antes de adicionar ao conjunto.')
                image_path=f'images/{identifier}.png';mask_path=f'masks/{identifier}.png'
                z.writestr(image_path,cv.imencode('.png',img)[1].tobytes())
                z.writestr(mask_path,cv.imencode('.png',mask)[1].tobytes())
                manifest.append({'id':identifier,'group':group,'split':split,'image':image_path,'mask':mask_path})
            z.writestr('manifest.json',json.dumps({'data_type':'real','provenance':'Origem declarada pelo usuário. Conferir antes de treinar.','scenes':manifest},ensure_ascii=False,indent=2))
        return Response(stream.getvalue(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="conjunto-luz-sombra.zip"'})
    except (ValueError,TypeError,KeyError) as e: raise HTTPException(400,str(e)) from e
    except Exception as e: raise HTTPException(400,'Não foi possível preparar o conjunto de imagens.') from e
