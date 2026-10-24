"""Processamento próprio: sinal preservado, ramificações explícitas e unidades em pixels."""
from dataclasses import dataclass, asdict, fields
import base64
import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Config:
    downsample: int = 1
    antialias: bool = True
    linearize: bool = False
    gamma: float = 1.0
    contrast: str = 'none'
    spatial: str = 'gaussian'
    kernel: int = 3
    frequency: str = 'none'
    cutoff: float = 0.12
    notch_x: float = 0.1
    notch_y: float = 0.0
    notch_radius: float = 0.02
    method: str = 'otsu'
    threshold: float = 0.5
    adaptive_block: int = 31
    adaptive_c: float = 5.0
    morphology: str = 'none'
    morph_kernel: int = 3
    edge: str = 'canny'
    roi: tuple = (0.0, 0.0, 1.0, 1.0)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError('Configuração deve ser objeto JSON.')
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError('Parâmetros desconhecidos: '+', '.join(sorted(unknown)))
        c = cls(**data)
        if type(c.downsample) is not int or not 1 <= c.downsample <= 8:
            raise ValueError('Amostragem deve ser inteira entre 1 e 8.')
        for k in (c.kernel, c.morph_kernel, c.adaptive_block):
            if type(k) is not int or k < 3 or k > 71 or k % 2 == 0:
                raise ValueError('Janelas devem ser ímpares entre 3 e 71.')
        if type(c.antialias) is not bool or type(c.linearize) is not bool:
            raise ValueError('Opções de aquisição devem ser booleanas.')
        nums = [c.gamma,c.cutoff,c.threshold,c.adaptive_c,c.notch_x,c.notch_y,c.notch_radius]
        if not all(isinstance(v,(int,float)) and np.isfinite(v) for v in nums):
            raise ValueError('Parâmetros numéricos inválidos.')
        if not .1 <= c.gamma <= 5 or not .005 <= c.cutoff <= .5 or not 0 <= c.threshold <= 1:
            raise ValueError('Gamma, frequência ou limiar fora do intervalo.')
        if not -40 <= c.adaptive_c <= 40 or not .002 <= c.notch_radius <= .2:
            raise ValueError('Parâmetro adaptativo/notch inválido.')
        if not -.49 <= c.notch_x <= .49 or not -.49 <= c.notch_y <= .49:
            raise ValueError('Centro notch em ciclos/pixel: -0,49 a 0,49.')
        options = {'contrast':['none','global','clahe'], 'spatial':['none','gaussian','median'],
                   'frequency':['none','lowpass','highpass','notch'],
                   'method':['otsu','manual','adaptive','centroid','knn','lda','nb'],
                   'morphology':['none','open','close','open_close'], 'edge':['canny','sobel']}
        for key, allowed in options.items():
            if getattr(c,key) not in allowed:
                raise ValueError('Opção inválida: '+key)
        if len(c.roi) != 4 or not all(isinstance(v,(int,float)) and np.isfinite(v) for v in c.roi):
            raise ValueError('ROI inválida.')
        x,y,w,h=c.roi
        if x<0 or y<0 or w<=0 or h<=0 or x+w>1.000001 or y+h>1.000001:
            raise ValueError('ROI normalizada deve estar dentro da imagem.')
        return c

    def as_dict(self):
        return asdict(self)


def decode_image(data, grayscale=False):
    if not data or len(data)>12*1024*1024:
        raise ValueError('Imagem vazia ou maior que 12 MB.')
    # Pillow inspeciona dimensões antes de alocar o buffer OpenCV completo.
    from PIL import Image
    from io import BytesIO
    with Image.open(BytesIO(data)) as p:
        if p.width*p.height>20_000_000:
            raise ValueError('Imagem excede 20 megapixels.')
        if p.mode not in ('RGB','RGBA','L','P'):
            raise ValueError('Use PNG/JPEG RGB ou escala de cinza de 8 bits.')
    img=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_GRAYSCALE if grayscale else cv.IMREAD_COLOR)
    if img is None:
        raise ValueError('Não foi possível decodificar a imagem.')
    return img


def png_data(img):
    ok, encoded=cv.imencode('.png',img)
    if not ok: raise ValueError('Falha ao codificar PNG.')
    return 'data:image/png;base64,'+base64.b64encode(encoded).decode()


def display_float(a):
    """Escala somente para visualização. Não retorna medida física."""
    if np.ptp(a)<1e-12: return np.zeros(a.shape,np.uint8)
    return np.round(255*(a-a.min())/np.ptp(a)).astype(np.uint8)


def srgb_to_linear(a):
    return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)


def crop_resample(image, c, mask=False):
    h,w=image.shape[:2]
    x,y,rw,rh=c.roi
    x0,y0=int(x*w),int(y*h)
    x1,y1=min(w,int(round((x+rw)*w))),min(h,int(round((y+rh)*h)))
    a=image[y0:y1,x0:x1]
    if min(a.shape[:2])<16: raise ValueError('ROI deve ter pelo menos 16 pixels em cada dimensão.')
    # Limite explícito: o resultado informa a resolução efetiva, não promete pixels originais.
    scale=min(1.,640/max(a.shape[:2]))/c.downsample
    size=(max(8,int(round(a.shape[1]*scale))),max(8,int(round(a.shape[0]*scale))))
    return cv.resize(a,size,interpolation=cv.INTER_NEAREST if mask or not c.antialias else cv.INTER_AREA)


def frequency_filter(a,c):
    if c.frequency=='none': return a.copy(),np.ones(a.shape,np.float32)
    # Padding refletido evita impor continuidade artificial entre bordas opostas.
    pad=24
    z=np.pad(a,pad,mode='reflect')
    fy,fx=np.meshgrid(np.fft.fftfreq(z.shape[0]),np.fft.fftfreq(z.shape[1]),indexing='ij')
    radial2=fx*fx+fy*fy
    low=np.exp(-radial2/(2*c.cutoff**2))
    if c.frequency=='lowpass': transfer=low
    elif c.frequency=='highpass': transfer=1-low
    else:
        d1=(fx-c.notch_x)**2+(fy-c.notch_y)**2
        d2=(fx+c.notch_x)**2+(fy+c.notch_y)**2
        transfer=(1-np.exp(-d1/(2*c.notch_radius**2)))*(1-np.exp(-d2/(2*c.notch_radius**2)))
    # Frequências de Nyquist são seus próprios conjugados. Simetrização exata em índices DFT.
    partner=transfer[np.ix_((-np.arange(z.shape[0]))%z.shape[0],(-np.arange(z.shape[1]))%z.shape[1])]
    transfer=(transfer+partner)/2
    inv=np.fft.ifft2(np.fft.fft2(z)*transfer)
    out=inv.real[pad:-pad,pad:-pad]
    H=np.fft.fftshift(transfer)
    return out.astype(np.float32),H


def spectrum(a):
    h,w=a.shape
    window=np.outer(np.hanning(h),np.hanning(w))
    power=np.abs(np.fft.fftshift(np.fft.fft2((a-a.mean())*window)))**2
    fy,fx=np.meshgrid(np.fft.fftshift(np.fft.fftfreq(h)),np.fft.fftshift(np.fft.fftfreq(w)),indexing='ij')
    usable=np.hypot(fx,fy)>=max(2/w,2/h)
    idx=np.argmax(np.where(usable,power,0))
    py,px=np.unravel_index(idx,a.shape)
    freq=float(np.hypot(fx[py,px],fy[py,px]))
    valid=np.ptp(a)>.01 and power[py,px]>1e-10
    total=float(power[usable].sum())
    return display_float(np.log1p(power)),{
        'frequency_cycles_per_pixel':freq if valid else None,
        'spacing_pixels':1/freq if valid and freq else None,
        'stripe_orientation_deg':float((np.degrees(np.arctan2(fy[py,px],fx[py,px]))+90)%180) if valid else None,
        'peak_power_fraction':float(power[py,px]/total) if valid and total else None,
        'interpretation':'Pico dominante após remoção de média e janela Hann; uma borda isolada também gera espectro. Não comprova periodicidade.'}


def prepare(image,c):
    sample=crop_resample(image,c)
    rgb=cv.cvtColor(sample,cv.COLOR_BGR2RGB).astype(np.float32)/255
    channels=srgb_to_linear(rgb) if c.linearize else rgb
    signal=channels@np.array([.2126,.7152,.0722],np.float32)
    point=np.clip(signal,0,1)**c.gamma
    u=np.round(point*255).astype(np.uint8)
    if c.contrast=='global': u=cv.equalizeHist(u)
    elif c.contrast=='clahe': u=cv.createCLAHE(2.,(8,8)).apply(u)
    if c.spatial=='gaussian': u=cv.GaussianBlur(u,(c.kernel,c.kernel),0)
    elif c.spatial=='median': u=cv.medianBlur(u,c.kernel)
    filtered,H=frequency_filter(u.astype(np.float32)/255,c)
    # A resposta de alta passagem é assinada. Recentragem só para a ramificação de segmentação.
    segment_input=np.clip(filtered+.5 if c.frequency=='highpass' else filtered,0,1)
    return {'sample':sample,'signal':signal,'point':point,'spatial':u,'filtered':filtered,
            'input':segment_input,'transfer':H}


FEATURE_NAMES=['intensidade','media_local_9','desvio_local_9','gradiente','contraste_local']

def features(a):
    a=a.astype(np.float32)
    mean=cv.GaussianBlur(a,(9,9),0)
    var=np.maximum(cv.GaussianBlur(a*a,(9,9),0)-mean*mean,0)
    gx=cv.Sobel(a,cv.CV_32F,1,0,ksize=3)/8
    gy=cv.Sobel(a,cv.CV_32F,0,1,ksize=3)/8
    return np.stack([a,mean,np.sqrt(var),np.hypot(gx,gy),a-mean],axis=-1)


def threshold_mask(a,c):
    u=np.round(np.clip(a,0,1)*255).astype(np.uint8)
    if c.method=='manual': return (a<c.threshold).astype(np.uint8)*255
    if c.method=='adaptive':
        return cv.adaptiveThreshold(u,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY_INV,c.adaptive_block,c.adaptive_c)
    return cv.threshold(u,0,255,cv.THRESH_BINARY_INV+cv.THRESH_OTSU)[1]


def clean_mask(mask,c):
    k=cv.getStructuringElement(cv.MORPH_ELLIPSE,(c.morph_kernel,c.morph_kernel))
    m=mask.copy()
    if c.morphology in ('open','open_close'): m=cv.morphologyEx(m,cv.MORPH_OPEN,k)
    if c.morphology in ('close','open_close'): m=cv.morphologyEx(m,cv.MORPH_CLOSE,k)
    return m


def compare_masks(pred,truth):
    if truth.shape!=pred.shape: raise ValueError('Máscara de referência deve ter a mesma dimensão da imagem.')
    if not np.isin(truth,[0,128,255]).all(): raise ValueError('Rótulos: 0=iluminado, 255=sombra, 128=ignorar.')
    valid=truth!=128
    n=int(valid.sum())
    if not n: raise ValueError('Máscara sem pixels rotulados.')
    y=truth[valid]==255;p=pred[valid]>0
    tp=int(np.sum(y&p));tn=int(np.sum(~y&~p));fp=int(np.sum(~y&p));fn=int(np.sum(y&~p))
    div=lambda x,z: float(x/z) if z else 0.
    f1s=div(2*tp,2*tp+fp+fn);f1l=div(2*tn,2*tn+fp+fn)
    return {'pixels_valid':n,'coverage':n/truth.size,'tp':tp,'tn':tn,'fp':fp,'fn':fn,
            'iou_shadow':div(tp,tp+fp+fn),'f1_shadow':f1s,'macro_f1':(f1s+f1l)/2,
            'balanced_accuracy':(div(tp,tp+fn)+div(tn,tn+fp))/2,
            'shadow_fraction_error_pp':float(100*(p.mean()-y.mean())),
            'scope':'Somente pixels rotulados; macro-F1/BA usam duas classes fixas, zero em denominador vazio.'}


def analyze(image,c,model=None,truth=None):
    effective=c
    if model is not None:
        trained=model['preprocessing']
        overrides={k:v for k,v in trained.items() if k not in ['method','roi','morphology','morph_kernel','edge']}
        effective=Config.from_dict({**c.as_dict(),**overrides})
    stages=prepare(image,effective)
    a=stages['input']; signal=stages['signal']
    contrast=float(np.quantile(signal,.95)-np.quantile(signal,.05))
    if model is None:
        mask=threshold_mask(a,effective)
    else:
        from .learning import predict
        mask=predict(model,features(a).reshape(-1,len(FEATURE_NAMES))).reshape(a.shape).astype(np.uint8)*255
    cleaned=clean_mask(mask,effective)
    u=np.round(a*255).astype(np.uint8)
    if c.edge=='canny': edges=cv.Canny(u,50,150)
    else:
        gx=cv.Sobel(a,cv.CV_32F,1,0);gy=cv.Sobel(a,cv.CV_32F,0,1)
        edges=display_float(np.hypot(gx,gy))
    spec,desc=spectrum(signal)
    counts,labels,stats,centroids=cv.connectedComponentsWithStats(cleaned,connectivity=8)
    components=[]
    for i in range(1,counts):
        x,y,w,h,area=stats[i]
        if area>=3: components.append({'area_px':int(area),'x':int(x),'y':int(y),'width':int(w),'height':int(h),'centroid':[float(v) for v in centroids[i]]})
    overlay=stages['sample'].copy()
    tint=overlay.copy();tint[cleaned>0]=[150,75,30]
    overlay=cv.addWeighted(overlay,.5,tint,.5,0)
    contours,_=cv.findContours(cleaned,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    cv.drawContours(overlay,contours,-1,(255,225,40),1)
    warnings=['Intensidade de câmera sem calibração física. Não representa irradiância, PPFD, PAR ou DLI.']
    if contrast<.03: warnings.append('Contraste insuficiente: a área segmentada não é uma medida confiável de sombra.')
    if effective.linearize: warnings.append('Inversa sRGB aplicada como hipótese; não é calibração da resposta do sensor.')
    if effective.frequency!='none': warnings.append('Filtro em frequência altera também padrões físicos: compare com a referência antes de concluir melhoria.')
    if model: warnings.append('Pré-processamento do modelo fixado no treinamento; parâmetros efetivos informados na exportação.')
    raw_metrics={'mean_signal':float(signal.mean()),'std_signal':float(signal.std()),
                 'cv_signal':float(signal.std()/signal.mean()) if signal.mean()>1e-8 else None,
                 'saturated_fraction':float(np.mean(np.max(stages['sample'],axis=2)>=254)),
                 'interpretation':'Estatísticas do sinal anterior a gamma, equalização e filtros; não são uniformidade física validada.'}
    result={'config_requested':c.as_dict(),'config_effective':effective.as_dict(),
            'resolution':{'original':[image.shape[1],image.shape[0]],'analyzed':[a.shape[1],a.shape[0]],'max_side_before_downsample':640},
            'raw_signal':raw_metrics,'descriptors':desc,'warnings':warnings,
            'segmentation':{'shadow_fraction':float(np.mean(cleaned>0)) if contrast>=.03 else None,
                            'raw_shadow_fraction':float(np.mean(mask>0)) if contrast>=.03 else None,
                            'component_count':len(components),'components':components[:200]},
            'model':{'id':model['kind'],'data_type':model['data_type'],'name':model['name']} if model else None}
    if truth is not None:
        if truth.shape!=image.shape[:2]: raise ValueError('Referência deve corresponder à imagem original inteira.')
        ref=crop_resample(truth,effective,mask=True)
        result['evaluation']=compare_masks(cleaned,ref)
    visuals={'original':stages['sample'],'sinal':np.round(signal*255).astype(np.uint8),
             'pontual':np.round(stages['point']*255).astype(np.uint8),'espacial':stages['spatial'],
             'frequencia':display_float(stages['filtered']),'espectro':spec,
             'transferencia':np.round(np.clip(stages['transfer'],0,1)*255).astype(np.uint8),'mascara_bruta':mask,'mascara':cleaned,
             'bordas':edges,'sobreposicao':overlay}
    return result,visuals
