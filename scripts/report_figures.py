"""Figuras científicas e tabelas derivadas dos resultados efetivamente executados."""
from pathlib import Path
import argparse,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import cv2 as cv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from luzsombra.core import Config,analyze,frequency_filter,spectrum
from luzsombra.demo import scene
from luzsombra.public_benchmark import read_pairs

ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans'})


def save(fig,path):
    fig.savefig(path,dpi=240,bbox_inches='tight',facecolor='white');plt.close(fig)


def generate(dest):
    dest=Path(dest);images=dest/'images';images.mkdir(parents=True,exist_ok=True)
    image,truth,_=scene(103,'faixas')
    report,visual=analyze(image,Config(),truth=truth)
    fig,axes=plt.subplots(2,3,figsize=(10,5.2))
    for ax,(key,title) in zip(axes.ravel(),[('original','(a) Imagem artificial'),('sinal','(b) Sinal preservado'),('espectro','(c) Fourier 2D · log potência'),('espacial','(d) Gaussiano 3×3'),('mascara','(e) Máscara · Otsu'),('sobreposicao','(f) Regiões classificadas')]):
        a=visual[key];ax.imshow(cv.cvtColor(a,cv.COLOR_BGR2RGB) if a.ndim==3 else a,cmap='gray',vmin=0,vmax=255);ax.set_title(title);ax.axis('off')
    fig.tight_layout();save(fig,images/'etapas_sinteticas.png')
    y,x=np.mgrid[:128,:192];a=(.5+.2*np.sin(2*np.pi*x/16)+.15*np.sin(2*np.pi*y/8)).astype(np.float32)
    c=Config(frequency='notch',notch_x=1/16,notch_y=0,notch_radius=.008)
    b,H=frequency_filter(a,c)
    basis=np.stack([np.ones(a.shape),np.sin(2*np.pi*x/16),np.cos(2*np.pi*x/16),np.sin(2*np.pi*y/8),np.cos(2*np.pi*y/8)],-1)[16:-16,16:-16].reshape(-1,5)
    def amplitudes(z):
        v=np.linalg.lstsq(basis,z[16:-16,16:-16].ravel(),rcond=None)[0]
        return [float(np.hypot(v[1],v[2])),float(np.hypot(v[3],v[4]))]
    before,after=amplitudes(a),amplitudes(b)
    fig,axes=plt.subplots(1,3,figsize=(10,2.9))
    for ax,z,title in zip(axes,[a,np.fft.fftshift(np.log1p(abs(np.fft.fft2(a-a.mean()))**2)),b],['Sinal com duas frequências','Espectro antes do filtro','Resposta após notch em ±1/16']):
        ax.imshow(z,cmap='gray');ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
    fig.tight_layout();save(fig,images/'notch_controlado.png')
    high=(.5+.4*np.sin(2*np.pi*x*.375)).astype(np.float32)
    near=cv.resize(high,(96,64),interpolation=cv.INTER_NEAREST);area=cv.resize(high,(96,64),interpolation=cv.INTER_AREA)
    fig,ax=plt.subplots(figsize=(6.8,2.7))
    ax.plot(near[30,:32],color='#254f74',label='Vizinho · fator 2');ax.plot(area[30,:32],color='#af721e',label='Média de área · fator 2')
    ax.set(xlabel='Índice na imagem reduzida',ylabel='Sinal normalizado',ylim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();save(fig,images/'amostragem.png')
    audit={'notch':{'before':before,'after':after,'attenuation_x_percent':100*(1-after[0]/before[0]),'change_y_percent':100*(after[1]/before[1]-1)},
           'aliasing':{'original_frequency':.375,'reduced_nearest_peak':spectrum(near)[1]['frequency_cycles_per_pixel'],'reduced_area_peak':spectrum(area)[1]['frequency_cycles_per_pixel']},
           'synthetic_analysis':report}
    public=json.loads((ROOT/'evidence/sbu/evaluation.json').read_text(encoding='utf-8'))
    kinds=['manual','otsu','adaptive','centroid','knn','lda','nb'];names=['Manual','Otsu','Adaptativa','Centroide','kNN','LDA','Naive Bayes']
    means=np.array([public['test'][k]['macro_f1'] for k in kinds]);cis=np.array([public['test'][k]['macro_f1_bootstrap_image_95'] for k in kinds])
    fig,ax=plt.subplots(figsize=(7,3.1));ax.barh(names,means,color=['#8e9ca8']*3+['#254f74']*4)
    ax.errorbar(means,np.arange(len(kinds)),xerr=np.maximum(0,np.stack([means-cis[:,0],cis[:,1]-means])),fmt='none',ecolor='#a86b16',capsize=3)
    ax.set(xlim=(0,1),xlabel='F1 macro · média por imagem · IC bootstrap de 95%');ax.invert_yaxis();ax.grid(axis='x',alpha=.18);fig.tight_layout();save(fig,images/'comparacao_sbu.png')
    rows,_,_,_=read_pairs(ROOT/'data/external/SBU-shadow.zip')
    test={r['id']:r for r in rows if r['split']=='test'}
    scores=sorted(public['test']['lda']['per_scene'],key=lambda v:(v['macro_f1'],v['id']))
    chosen=[scores[0],scores[len(scores)//2],scores[-1]]
    model=json.loads((ROOT/'evidence/sbu/models/lda.json').read_text(encoding='utf-8'))
    fig,axes=plt.subplots(3,4,figsize=(10,7))
    audit['qualitative_examples']=[]
    for i,s in enumerate(chosen):
        row=test[s['id']];rep,v=analyze(row['image'],Config(method='lda'),model,row['mask'])
        truth=cv.resize(row['mask'],(v['mascara'].shape[1],v['mascara'].shape[0]),interpolation=cv.INTER_NEAREST)
        pred=v['mascara']>0;t=truth>0
        error=np.full((*pred.shape,3),230,np.uint8);error[pred&~t]=[195,67,56];error[~pred&t]=[225,169,38]
        for j,z in enumerate([cv.cvtColor(v['original'],cv.COLOR_BGR2RGB),truth,v['mascara'],error]):
            axes[i,j].imshow(z,cmap='gray',vmin=0,vmax=255);axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
            if i==0:axes[i,j].set_title(['Fotografia SBU','Referência externa','Predição · LDA','FP vermelho · FN amarelo'][j])
        axes[i,0].set_ylabel(('Menor','Mediano','Maior')[i]+f'\nF1={s["macro_f1"]:.3f}',fontsize=8)
        audit['qualitative_examples'].append({'id':s['id'],'macro_f1':s['macro_f1'],'selection':['minimum','median','maximum'][i]})
    fig.tight_layout();save(fig,images/'casos_sbu.png')
    table=[]
    for k,n in zip(kinds,names):
        m=public['test'][k];lo,hi=m['macro_f1_bootstrap_image_95']
        table.append(f'{n} & {m["macro_f1"]:.3f} & [{lo:.3f}; {hi:.3f}] & {m["iou_shadow"]:.3f} & {m["area_mae_pp"]:.2f} & {m["ber_percent"]:.1f} '+r'\\')
    (dest/'metricas_sbu.tex').write_text('\\begin{tabular}{@{}lccccc@{}}\\toprule\nMétodo & F1 macro & IC exploratório 95\\% & IoU sombra & MAE área (p.p.) & BER (\\%)\\\\\\midrule\n'+'\n'.join(table).replace('.',',')+'\n\\bottomrule\n\\end{tabular}\n',encoding='utf-8')
    (dest/'auditoria_figuras.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(audit['notch']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',default=str(ROOT.parent/'Relatorio_LuzSombra_IEEE'));generate(p.parse_args().destination)
