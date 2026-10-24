import numpy as np
import cv2 as cv
import pytest
from luzsombra.core import Config,analyze,spectrum,frequency_filter,srgb_to_linear,compare_masks,crop_resample,clean_mask
from luzsombra.demo import scene


def test_known_sinusoidal_frequency_orientation():
    x=np.arange(256);a=np.tile(.5+.3*np.cos(2*np.pi*x/32),(192,1)).astype(np.float32)
    _,d=spectrum(a)
    assert abs(d['spacing_pixels']-32)<.01
    assert abs(d['stripe_orientation_deg']-90)<.01


def test_notch_rejects_target_and_preserves_unrelated_frequency():
    y,x=np.mgrid[:192,:256]
    a=(.5+.2*np.cos(2*np.pi*x/16)+.1*np.cos(2*np.pi*y/32)).astype(np.float32)
    c=Config(frequency='notch',notch_x=1/16,notch_y=0,notch_radius=.008)
    filtered,_=frequency_filter(a,c)
    def amplitude(z,wave): return abs(np.mean((z-z.mean())*wave))*2
    # Interior reduz influência de padding: comparar amplitude e não aparência remapeada.
    z=filtered[24:-24,32:-32];q=a[24:-24,32:-32]
    wx=np.cos(2*np.pi*x[24:-24,32:-32]/16);wy=np.cos(2*np.pi*y[24:-24,32:-32]/32)
    assert amplitude(z,wx)<amplitude(q,wx)*.15
    assert amplitude(z,wy)>amplitude(q,wy)*.8


def test_raw_signal_metrics_do_not_change_with_enhancement():
    image,_,_=scene(104)
    a,_=analyze(image,Config())
    b,_=analyze(image,Config(gamma=.6,contrast='clahe',frequency='highpass'))
    assert a['raw_signal']==b['raw_signal']


def test_sampling_alias_is_observable():
    checker=(np.indices((64,64)).sum(axis=0)%2*255).astype(np.uint8)
    c=Config(downsample=2)
    averaged=crop_resample(checker,c)
    nearest=crop_resample(checker,Config(downsample=2,antialias=False))
    assert averaged.mean()>120
    assert nearest.mean()==0


def test_reference_roi_and_sampling_align():
    image,mask,_=scene(103)
    c=Config(roi=(.1,.2,.7,.6),downsample=2)
    result,visuals=analyze(image,c,truth=mask)
    expected=crop_resample(mask,c,mask=True)
    assert expected.shape==visuals['mascara'].shape
    assert result['evaluation']['pixels_valid']==np.sum(expected!=128)


def test_unknown_reference_and_wrong_sizes_rejected():
    p=np.zeros((20,20),np.uint8)
    with pytest.raises(ValueError): compare_masks(p,np.full_like(p,128))
    with pytest.raises(ValueError): compare_masks(p,np.full_like(p,27))
    with pytest.raises(ValueError): compare_masks(p,np.zeros((21,20),np.uint8))


def test_opening_removes_speckle_but_changes_area():
    m=np.zeros((40,40),np.uint8);m[10:25,10:25]=255;m[1,1]=255
    clean=clean_mask(m,Config(morphology='open'))
    assert clean[1,1]==0
    assert np.sum(clean>0)<np.sum(m>0)


def test_constant_image_not_reported_as_shadow_measurement():
    image=np.full((32,32,3),120,np.uint8)
    report,_=analyze(image,Config())
    assert report['segmentation']['shadow_fraction'] is None
    assert report['descriptors']['spacing_pixels'] is None


def test_srgb_inverse_is_transfer_hypothesis():
    a=srgb_to_linear(np.array([0.,.04045,.5,1.]))
    assert a[0]==0 and a[-1]==1
    assert abs(a[2]-.21404114)<1e-6


@pytest.mark.parametrize('bad',[{'kernel':4},{'roi':[0,0,2,1]},{'cutoff':float('nan')},{'downsample':0},{'method':'fake'},{'unknown':1}])
def test_invalid_config(bad):
    with pytest.raises(ValueError): Config.from_dict(bad)
