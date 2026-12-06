"""Batched likelihood of radial displacement from independent Bayer edge patches."""
import numpy as np
import torch
from torch.nn import functional as F
from demosaic.formats import bayer_phases
from demosaic.lateral_ca import RadialCA


@torch.inference_mode()
def measured_radial(raw, pattern, profile, shot, read, *, device='cuda', indices=None):
    h,w=raw.shape
    side=min(144,min(h,w)//4*2)
    if side<48:return profile,dict(counts=[0,0])
    raw=torch.as_tensor(raw)
    rows=np.unique(np.linspace(0,h-side,20).astype(int)//2*2)
    cols=np.unique(np.linspace(0,w-side,26).astype(int)//2*2)
    origins=[(y,x) for y in rows for x in cols]
    if indices is not None:origins=[origins[i] for i in indices]
    device=torch.device(device);radius=np.hypot(h,w)/2
    y,x=torch.meshgrid(torch.arange(side,device=device),torch.arange(side,device=device),indexing='ij')
    c=torch.as_tensor(bayer_phases(pattern),device=device).reshape(2,2)[y%2,x%2]
    mask=F.one_hot(c.long(),3).permute(2,0,1).float()[None]
    def gaussian(v,sigma):
        r=int(4*sigma+.5);t=torch.arange(-r,r+1,device=device)/sigma
        kernel=(-.5*t.square()).softmax(0);nc=v.shape[1]
        v=F.conv2d(F.pad(v,(r,r,0,0),mode='reflect'),kernel[None,None,None,:].expand(nc,1,1,-1),groups=nc)
        return F.conv2d(F.pad(v,(0,0,r,r),mode='reflect'),kernel[None,None,:,None].expand(nc,1,-1,1),groups=nc)
    densities=gaussian(mask,1.25);yy,xx=y[12:-12:2,12:-12:2],x[12:-12:2,12:-12:2]
    knots=torch.tensor(profile.radii,device=device,dtype=torch.float32)
    tab=torch.tensor((profile.red,profile.blue),device=device,dtype=torch.float32)
    trial=torch.arange(-2.,2.25,.5,device=device)
    fits=[[],[]]
    for start in range(0,len(origins),24):
        xy=origins[start:start+24]
        patches=torch.stack([raw[i:i+side,j:j+side] for i,j in xy]).to(device,dtype=torch.float32)[:,None]
        filtered=gaussian(patches*mask,1.25)/densities
        band=filtered-gaussian(filtered,3.)
        green=band[:,1,12:-12:2,12:-12:2]
        orig=torch.tensor(xy,device=device,dtype=torch.float32)
        cy,cx=(orig+side/2-orig.new_tensor([h/2,w/2])).unbind(1)
        dist=(cx.square()+cy.square()).sqrt();center=dist/radius
        accept=(center>=.12)&((patches>.96).float().mean((1,2,3))<=.1)
        variance=shot*patches.mean((1,2,3)).clamp_min(0)+read
        accept&=green.square().mean((1,2)) >= (.5*variance).clamp_min(1.e-10)
        rx=orig[:,1,None,None]+xx-w/2;ry=orig[:,0,None,None]+yy-h/2
        r=(rx.square()+ry.square()).sqrt()/radius
        ix=torch.searchsorted(knots,r.contiguous()).clamp(1,len(knots)-1)
        f=((r-knots[ix-1])/(knots[ix]-knots[ix-1])).clamp(0,1)
        scale=(tab[:,ix-1]*(1-f)+tab[:,ix]*f).transpose(0,1)
        nx=cx/dist.clamp_min(1);ny=cy/dist.clamp_min(1)
        xg=xx+(scale*rx[:,None])+0.0
        yg=yy+(scale*ry[:,None])
        def grid(g,d):
            locations=g[:,:,None]+(d[:,None]*trial)[...,None,None][:,None]
            return (locations+.5)*(2/side)-1
        coords=torch.stack((grid(xg,nx),grid(yg,ny)),-1)
        n,nc,nt,nr,ncol,_=coords.shape
        a=F.grid_sample(band[:,(0,2)].reshape(n*nc,1,side,side),coords.reshape(n*nc,nt*nr,ncol,2),align_corners=False).reshape(n,nc,nt,nr,ncol)
        score=(a*green[:,None,None]).sum((-1,-2))/(a.square().sum((-1,-2))*green.square().sum((-1,-2))[:,None,None]).clamp_min(1.e-24).sqrt()
        best=score.argmax(2,keepdim=True);z=score.gather(2,best);l=score.gather(2,(best-1).clamp_min(0));q=score.gather(2,(best+1).clamp_max(nt-1))
        curvature=2*z-l-q
        valid=(accept[:,None,None]&(best>0)&(best<nt-1)&(z>.88)&(curvature>.002)).squeeze(2)
        shift=trial[best]+.25*(q-l)/curvature.clamp_min(.002)
        record=torch.stack((center[:,None].expand(n,2),shift[:,:,0],(curvature*(z-.87))[:,:,0]),-1)
        for i in range(2):fits[i].extend(record[:,i][valid[:,i]].double().cpu().numpy().tolist())
    # Identical robust r,r^3 fit and endpoint extrapolation to ca_edges.refine_profile.
    knots=np.unique(np.r_[profile.radii,np.linspace(0,1,13)]);tables=[];coeffs=[]
    for rows,table in zip(fits,(profile.red,profile.blue),strict=True):
        coeff=np.zeros(2)
        if len(rows)>=8:
            r,s,ev=np.asarray(rows).T;design=np.column_stack((r,r**3));ev=ev/np.median(ev);weight=ev.copy()
            for _ in range(5):
                a=design.T*weight;coeff=np.linalg.solve(a@design+np.eye(2)*.1,a@s)
                weight=ev*np.minimum(1,.15/np.abs(s-design@coeff).clip(1.e-9))
        coeffs.append(coeff.tolist());tables.append(tuple(np.interp(knots,profile.radii,table)+np.clip(coeff[0]+coeff[1]*knots**2,-3,3)/radius))
    return RadialCA(tuple(knots),*tables),dict(counts=list(map(len,fits)),radial_residual_px=coeffs)
