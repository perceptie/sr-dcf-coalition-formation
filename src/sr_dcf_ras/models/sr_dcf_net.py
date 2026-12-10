"""Recurrent-depth, pre-normalized heterogeneous attention actor and centralized critic."""
import numpy as np
import torch
from torch import nn
from ..env.observations import FR,FT,FE,CRITIC_CONTEXT

D=64
HEADS=4
HEAD_DIM=16

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln=nn.LayerNorm(D)
        self.ffln=nn.LayerNorm(D)
        self.q=nn.Linear(D,64)
        self.k=nn.Linear(D,64)
        self.v=nn.Linear(D,64)
        self.out=nn.Linear(64,D)
        self.ff=nn.Sequential(nn.Linear(D,32),nn.ReLU(),nn.Linear(32,D))
    def forward(self,x,y,ymask,edge=None):
        b,n,_=x.shape
        m=y.shape[1]
        h=self.ln(x)
        j=h if x is y else self.ln(y)
        q=self.q(h).reshape(b,n,HEADS,HEAD_DIM).transpose(1,2)
        k=self.k(j).reshape(b,m,HEADS,HEAD_DIM).transpose(1,2)
        v=self.v(j).reshape(b,m,HEADS,HEAD_DIM).transpose(1,2)
        scores=q@k.transpose(-2,-1)/4.
        if edge is not None:
            scores=scores+edge[...,0]
        weights=scores.masked_fill(~ymask[:,None,None,:],torch.finfo(scores.dtype).min).softmax(-1)*ymask[:,None,None,:]
        value=weights@v
        if edge is not None:
            value=value+(weights[...,None]*edge[...,1:]).sum(-2)
        out=x+self.out(value.transpose(1,2).reshape(b,n,64))
        return out+self.ff(self.ffln(out))

def pool(x,mask):
    return (x*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)

class Actor(nn.Module):
    def __init__(self,kind='SR-DCF'):
        super().__init__()
        self.kind=kind
        self.rin=nn.Linear(FR,D)
        self.tin=nn.Linear(FT,D)
        self.rs=Block()
        self.ts=Block()
        self.cross=nn.ModuleList([Block() for _ in range(2)])
        self.edge=nn.Sequential(nn.Linear(FE,24),nn.ReLU(),nn.Linear(24,HEADS*(HEAD_DIM+1))) if kind=='SR-DCF' else None
        self.context=nn.Linear(3*D,D)
        self.task=nn.Linear(D,D)
        self.pair=nn.Linear(HEADS*(HEAD_DIM+1) if self.edge is not None else FE,D)
        self.score=nn.Linear(D,1)
        self.hold=nn.Linear(D,1)
        nn.init.constant_(self.hold.bias,-1.)
    def forward(self,r,t,e,rm,tm,mask):
        r,t=self.rin(r),self.tin(t)
        for _ in range(2):
            r=self.rs(r,r,rm)
            t=self.ts(t,t,tm)
        features=self.edge(e) if self.edge is not None else e
        fwd=rev=None
        if self.edge is not None:
            fwd=features.unflatten(-1,(HEADS,HEAD_DIM+1)).permute(0,3,1,2,4)
            rev=fwd.transpose(2,3)
        for block in self.cross:
            r,t=block(r,t,tm,fwd),block(t,r,rm,rev)
        ctx=self.context(torch.cat([r[:,0],pool(r,rm),pool(t,tm)],-1))
        scores=self.score(torch.tanh(ctx[:,None]+self.task(t)+self.pair(features[:,0]))).squeeze(-1)
        hold=self.hold(ctx)
        hold=torch.where(tm.any(dim=1,keepdim=True),hold,torch.zeros_like(hold))
        return torch.cat([scores.float().masked_fill(~mask,-1e8),hold],-1)
    def export(self,path):
        np.savez(path,kind=np.array(self.kind),**{n:x.detach().cpu().numpy() for n,x in self.state_dict().items()})

class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.rin=nn.Linear(FR,64)
        self.tin=nn.Linear(FT,64)
        self.att=nn.MultiheadAttention(64,4,batch_first=True)
        self.query=nn.Parameter(torch.zeros(1,1,64))
        width = 64 + CRITIC_CONTEXT
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64),nn.Tanh(),nn.Linear(64,1))
    def forward(self,r,t,rm,tm,progress):
        nodes=torch.cat([self.rin(r),self.tin(t)],1)
        out,_=self.att(self.query.expand(len(r),-1,-1),nodes,nodes,key_padding_mask=~torch.cat([rm,tm],1),need_weights=False)
        return self.out(torch.cat([out[:,0],progress],-1)).squeeze(-1)

def batch(obs,device,edge_dtype=np.float32):
    b=len(obs)
    n=max(len(o['r']) for o in obs)
    m=max(1,max(len(o['t']) for o in obs))
    r=np.zeros((b,n,FR),np.float32)
    t=np.zeros((b,m,FT),np.float32)
    e=np.zeros((b,n,m,FE),edge_dtype)
    rm=np.zeros((b,n),bool)
    tm=np.zeros((b,m),bool)
    mask=tm.copy()
    for j,o in enumerate(obs):
        nr,nt=len(o['r']),len(o['t'])
        r[j,:nr],t[j,:nt],e[j,:nr,:nt],mask[j,:nt]=o['r'],o['t'],o['e'],o['mask']
        rm[j,:nr]=True
        tm[j,:nt]=True
    return tuple(torch.as_tensor(a,device=device) for a in (r,t,e,rm,tm,mask))

def critic_batch(obs,device):
    n=max(len(a) for a,_,_ in obs)
    m=max(1,max(len(b) for _,b,_ in obs))
    r=np.zeros((len(obs),n,FR),np.float32)
    t=np.zeros((len(obs),m,FT),np.float32)
    rm=np.zeros((len(obs),n),bool)
    tm=np.zeros((len(obs),m),bool)
    for i,(a,b,_) in enumerate(obs):
        r[i,:len(a)],t[i,:len(b)]=a,b
        rm[i,:len(a)],tm[i,:len(b)]=True,True
    return tuple(torch.as_tensor(a,device=device) for a in (r,t,rm,tm,np.stack([o[2] for o in obs])))

