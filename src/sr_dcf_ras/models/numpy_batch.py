"""Vectorized float32 inference on contemporaneous or replayed local graphs of equal size."""
import numpy as np


def normalized(x):
    z=x-x.sum(axis=-1,keepdims=True)/64
    inv=(np.einsum('...d,...d->...',z,z)/64+1e-5)**-.5
    return z*inv[...,None]


def projections(block,x):
    b,n=x.shape[:2]
    packed=normalized(x)@block.qkv+block.qkv_bias
    return packed.reshape(b,n,3,4,16).transpose(2,0,3,1,4)


def attend(q,k,v,edge=None,keymask=None):
    scores=(q@k.swapaxes(-2,-1))*.25
    if edge is not None:
        scores+=edge[...,0]
    if keymask is not None:
        scores=np.where(keymask[:,None,None,:],scores,-1e8)
    scores-=scores.max(-1,keepdims=True)
    weights=np.exp(scores,out=scores)
    weights/=weights.sum(-1,keepdims=True)
    value=weights@v
    if edge is not None:
        value+=np.einsum('bhnm,bhnmd->bhnd',weights,edge[...,1:])
    return value.transpose(0,2,1,3).reshape(len(q),q.shape[2],64)


def finish(block,x,value):
    out=x+(value@block.out+block.out_bias)
    hidden=normalized(out)@block.ff1+block.ff1_bias
    return out+(np.maximum(hidden,0)@block.ff2+block.ff2_bias)


def batch_forward(actor,obs):
    """Each row keeps its ego, delivered intentions and mask. Caller provides compatible shapes."""
    r=actor.linear(np.stack([o['r'] for o in obs]),'rin')
    t=actor.linear(np.stack([o['t'] for o in obs]),'tin')
    if t.shape[1]==0:
        return np.zeros((len(obs),1),np.float32)
    n=r.shape[1]
    for _ in range(2):
        r=finish(actor.rs,r,attend(*projections(actor.rs,r)))
        t=finish(actor.ts,t,attend(*projections(actor.ts,t)))
    edges=np.stack([o['e'] for o in obs])
    fwd=rev=None
    if actor.kind=='SR-DCF':
        edges=actor.linear(np.maximum(actor.linear(edges,'edge.0'),0),'edge.2')
        fwd=edges.reshape(len(obs),n,t.shape[1],4,17).transpose(0,3,1,2,4)
        rev=fwd.swapaxes(2,3)
    for block in actor.cross:
        both=np.concatenate((r,t),axis=1)
        q,k,v=projections(block,both)
        rv=attend(q[:,:,:n],k[:,:,n:],v[:,:,n:],fwd)
        tv=attend(q[:,:,n:],k[:,:,:n],v[:,:,:n],rev)
        both=finish(block,both,np.concatenate((rv,tv),axis=1))
        r,t=both[:,:n],both[:,n:]
    ctx=actor.linear(np.concatenate((r[:,0],r.mean(1),t.mean(1)),axis=-1),'context')
    scores=actor.linear(np.tanh(ctx[:,None]+actor.linear(t,'task')+actor.linear(edges[:,0],'pair')),'score')[...,0]
    mask=np.stack([o['mask'] for o in obs])
    return np.concatenate((np.where(mask,scores,-1e8),actor.linear(ctx,'hold')),axis=-1)


class PairedSelf:
    """Encode the robot and task node sets together while retaining separate learned weights."""
    def __init__(self,robot,task):
        for name in ('qkv','qkv_bias','ff1','ff1_bias','ff2','ff2_bias','out','out_bias'):
            a,b=getattr(robot,name),getattr(task,name)
            value=np.stack((a,b))
            setattr(self,name,value[:,None,:] if a.ndim==1 else value)

    def __call__(self,r,t):
        n,m=len(r),len(t)
        length=max(n,m)
        both=np.zeros((2,length,64),np.float32)
        both[0,:n],both[1,:m]=r,t
        mask=np.arange(length)[None,:]<np.array([[n],[m]])
        for _ in range(2):
            both=finish(self,both,attend(*projections(self,both),keymask=mask))
        return both[0,:n],both[1,:m]
