"""Inference-only fused projections for four-head NumPy attention."""
import numpy as np

def dense(x, weight):
    # Rollout GEMVs are tiny. Direct reductions avoid threaded BLAS dispatch
    # for a single row or output while leaving matrix-matrix kernels intact.
    if x.ndim == 1 or x.shape[-2] == 1 or weight.shape[-1] == 1:
        return np.einsum('...i,ij->...j', x, weight, optimize=False)
    return x @ weight


class FastBlock:
    def __init__(self,w,name):
        def weight(key):
            return w[name+'.'+key+'.weight']
        def bias(key):
            return w[name+'.'+key+'.bias']
        # Fold the learned affine part of LayerNorm into its following linear map.
        qkv=np.concatenate([weight(k) for k in ('q','k','v')],axis=1)
        self.qkv=np.ascontiguousarray(weight('ln')[:,None]*qkv)
        self.qkv_bias=dense(bias('ln'),qkv)+np.concatenate([bias(k) for k in ('q','k','v')])
        self.ff1=np.ascontiguousarray(weight('ffln')[:,None]*weight('ff.0'))
        self.ff1_bias=dense(bias('ffln'),weight('ff.0'))+bias('ff.0')
        self.ff2,self.ff2_bias=weight('ff.2'),bias('ff.2')
        self.out,self.out_bias=weight('out'),bias('out')
    @staticmethod
    def norm(x):
        # All features are width 64. einsum reduces rows directly without
        # materializing squared elements or dispatching two generic means.
        z=x-np.add.reduce(x,axis=1)[:,None]*(1/64)
        inv=(np.einsum('ij,ij->i',z,z)*(1/64)+1e-5)**-.5
        z*=inv[:,None]
        return z
    def projections(self,x):
        qkv=dense(self.norm(x),self.qkv)+self.qkv_bias
        return qkv.reshape(len(x),3,4,16).transpose(1,2,0,3)
    def attend(self,q,k,v,edge=None):
        scores=q@k.transpose(0,2,1)
        scores*=.25
        if edge is not None:
            scores+=edge[...,0]
        scores-=np.maximum.reduce(scores,axis=-1,keepdims=True)
        weights=np.exp(scores,out=scores)
        weights/=np.add.reduce(weights,axis=-1,keepdims=True)
        value=weights@v
        if edge is not None and edge.shape[-1]>1:
            value+=np.einsum('hnm,hnmd->hnd',weights,edge[...,1:],optimize=False)
        return value.transpose(1,0,2).reshape(q.shape[1],64)
    def finish(self,x,v):
        out=x+(dense(v,self.out)+self.out_bias)
        hidden=dense(self.norm(out),self.ff1)+self.ff1_bias
        return out+(dense(np.maximum(hidden,0),self.ff2)+self.ff2_bias)
    def self_attention(self,x):
        q,k,v=self.projections(x)
        return self.finish(x,self.attend(q,k,v))
    def cross_attention(self,r,t,fwd,rev):
        n,m=len(r),len(t)
        both=np.concatenate([r,t],axis=0)
        q,k,v=self.projections(both)
        rv=self.attend(q[:,:n],k[:,n:],v[:,n:],fwd)
        tv=self.attend(q[:,n:],k[:,:n],v[:,:n],rev)
        out=self.finish(both,np.concatenate([rv,tv],axis=0))
        return out[:n],out[n:]

