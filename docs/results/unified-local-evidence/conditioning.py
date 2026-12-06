"""Feature conditioning from the signed correlation of the two independently read green sites."""
import torch
from torch.nn import functional as F
from demosaic.spectral_ca import local_mean

def coordinates(raw,colors,shot,read,local):
    b,_,h,w=raw.shape
    device=raw.device
    a=shot.reshape(-1,1,1,1);v=read.reshape(-1,1,1,1)
    black=((v.sqrt()+1/65535)/.001).log2().div(3).tanh()
    gray=(((v+.18*a).sqrt()+1/65535)/.009).log2().div(3).tanh()
    common=torch.cat((torch.ones_like(black),black,gray),1).expand(b,-1,h,w)
    if not local:return common
    ids=colors.argsort(dim=1,stable=True)[:,1:3]
    green=raw[torch.arange(b,device=device)[:,None],ids]
    # Sample each lattice at the cell center. The linear interpolation within
    # one green phase never draws from the other phase's measurements.
    yy,xx=torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing='ij')
    xo=xx[None,None]+(.5-ids.remainder(2)[:,:,None,None])/2
    yo=yy[None,None]+(.5-ids.div(2,rounding_mode='floor')[:,:,None,None])/2
    grid=torch.stack(((xo+.5)*(2/w)-1,(yo+.5)*(2/h)-1),-1).flatten(0,1)
    green=F.grid_sample(green.flatten(0,1)[:,None],grid,padding_mode='border',align_corners=False).reshape(b,2,h,w)
    small=local_mean(green,3);wide=local_mean(green,9)
    level=wide.mean(1,keepdim=True).clamp_min(0)
    vari=(a*level+v+1/65535**2)
    def agreement(residual,n):
        cross=local_mean(residual[:,:1]*residual[:,1:],n)/vari
        return cross/(.3+cross.abs())
    fine=agreement(green-small,7);mid=agreement(small-wide,11)
    pedestal=v/vari
    mean=((level+1/65535)/.035).log2().div(4).tanh()
    return torch.cat((common,mean,pedestal,fine,mid),1)
