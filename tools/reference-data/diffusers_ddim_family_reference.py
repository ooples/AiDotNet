"""Reference outputs from diffusers (generated with 0.43.0) for DiffusersDdimFamilyReferenceTests.

DDPM, DDIM (set_alpha_to_one=False), PNDM (skip_prk_steps=True and False) and LCM run over Stable Diffusion's
scaled-linear betas in float64 with timestep_spacing="trailing", clip_sample=False, the toy model output
m(x) = 0.1 x + 0.05 from x = [1, -0.5, 0.25, 2], and noise z_i = sin(1.3 (step + 1) (i + 1)) patched into
diffusers' randn_tensor (DDPM, LCM). Also prints the trailing timestep grids and the LCM schedules.
Run it in the diffusers environment described in README.md.
"""
import math, torch, numpy as np
import diffusers
torch.set_default_dtype(torch.float64)
_to = torch.Tensor.to
def _to64(self,*a,**k):
    a=tuple(torch.float64 if x is torch.float32 else x for x in a)
    if k.get("dtype") is torch.float32: k["dtype"]=torch.float64
    return _to(self,*a,**k)
torch.Tensor.to=_to64
from diffusers import DDPMScheduler, DDIMScheduler, PNDMScheduler, LCMScheduler
import diffusers.schedulers.scheduling_ddpm as mddpm
import diffusers.schedulers.scheduling_lcm as mlcm
X0=[1.0,-0.5,0.25,2.0]
def f64(s):
    b=torch.linspace(0.00085**0.5,0.012**0.5,1000,dtype=torch.float64)**2
    s.betas=b; s.alphas=1-b; s.alphas_cumprod=torch.cumprod(s.alphas,0); s.one=torch.tensor(1.0)
    if hasattr(s,'final_alpha_cumprod'):
        s.final_alpha_cumprod = torch.tensor(1.0) if s.config.set_alpha_to_one else s.alphas_cumprod[0]
    return s
step=[0]
def fixed_noise(shape, generator=None, device=None, dtype=None, **k):
    i=torch.arange(1,shape[-1]+1,dtype=torch.float64)
    return torch.sin(1.3*(step[0]+1)*i).reshape(shape)
mddpm.randn_tensor=fixed_noise; mlcm.randn_tensor=fixed_noise
def run(s,n=10,**kw):
    s=f64(s); s.set_timesteps(n); s=f64(s)
    x=torch.tensor([X0]); step[0]=0
    ts=[int(t) for t in s.timesteps]
    for t in s.timesteps:
        out=0.1*x+0.05
        x=s.step(out,t,x,**kw).prev_sample
        step[0]+=1
    return ts,[repr(float(v)) for v in x[0]]
cfg=dict(num_train_timesteps=1000,beta_start=0.00085,beta_end=0.012,beta_schedule='scaled_linear',timestep_spacing='trailing')
print('DDPM10',run(DDPMScheduler(clip_sample=False,**cfg)))
for st in (True,False):
  for p in ('epsilon','v_prediction','sample'):
    print('DDIM',st,p,run(DDIMScheduler(clip_sample=False,prediction_type=p,set_alpha_to_one=st,**cfg))[1])
for skip in (True,False):
  for p in ('epsilon','v_prediction','sample'):
    try: r=run(PNDMScheduler(skip_prk_steps=skip,prediction_type=p,**cfg))
    except Exception as e: r=('ERR',str(e)[:80])
    print('PNDM',skip,p,r)
for n in (600,30,7,1):
    s=DDIMScheduler(**cfg); s.set_timesteps(n); t=[int(v) for v in s.timesteps]; print('grid',n,len(t),t[:4],t[-4:])
lcfg=dict(cfg); lcfg.pop('timestep_spacing')
s=LCMScheduler(**lcfg); s.set_timesteps(4); print('LCM4',[int(t) for t in s.timesteps])
s=LCMScheduler(**lcfg); s.set_timesteps(10); print('LCM10',[int(t) for t in s.timesteps])
print('LCM4run',run(LCMScheduler(**lcfg),n=4))
