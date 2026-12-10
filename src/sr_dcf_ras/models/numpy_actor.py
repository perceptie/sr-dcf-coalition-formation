"""CPU-only inference with exported PyTorch parameters; NumPy is the sole dependency."""
import numpy as np
from .numpy_blocks import dense, FastBlock

class NumpyActor:
    def __init__(self,path,paired_self=False):
        with np.load(path,allow_pickle=False) as data:
            self.kind=str(data['kind'])
            self.w={k:(np.ascontiguousarray(data[k].T) if k.endswith('.weight') and data[k].ndim==2 else data[k])
                    for k in data.files if k!='kind'}
        self.rs=FastBlock(self.w,'rs')
        self.ts=FastBlock(self.w,'ts')
        self.paired=None
        if paired_self:
            from ..models.numpy_batch import PairedSelf
            self.paired=PairedSelf(self.rs,self.ts)
        self.cross=[FastBlock(self.w,f'cross.{j}') for j in range(2)]
    def linear(self,x,name):
        out=dense(x,self.w[name+'.weight'])
        out+=self.w[name+'.bias']
        return out
    def __call__(self,o):
        if len(o['t'])==0:
            return np.zeros(1,np.float32)
        r,t=self.linear(o['r'],'rin'),self.linear(o['t'],'tin')
        if self.paired is not None:
            r,t=self.paired(r,t)
        else:
            for _ in range(2):
                r,t=self.rs.self_attention(r),self.ts.self_attention(t)
        features=o['e']
        fwd=rev=None
        if self.kind=='SR-DCF':
            features=self.linear(np.maximum(self.linear(features,'edge.0'),0),'edge.2')
            fwd=features.reshape(len(r),len(t),4,17).transpose(2,0,1,3)
            rev=fwd.transpose(0,2,1,3)
        if self.paired is None:
            for block in self.cross:
                r,t=block.cross_attention(r,t,fwd,rev)
        else:
            # Off-diagonal attention is exactly the two directed cross passes.
            # Diagonal blocks carry zero values and receive zero softmax mass.
            n=len(r)
            both=np.concatenate((r,t))
            joint=np.zeros((4,len(both),len(both),17 if fwd is not None else 1),np.float32)
            joint[:,:n,:n,0]=-np.inf
            joint[:,n:,n:,0]=-np.inf
            if fwd is not None:
                joint[:,:n,n:]=fwd
                joint[:,n:,:n]=rev
            for block in self.cross:
                both=block.finish(both,block.attend(*block.projections(both),joint))
            r,t=both[:n],both[n:]
        ctx=self.linear(np.concatenate([r[0],r.sum(0)/len(r),t.sum(0)/len(t)]),'context')
        score=self.linear(np.tanh(ctx+self.linear(t,'task')+self.linear(features[0],'pair')),'score')[:,0]
        return np.concatenate((np.where(o['mask'],score,-1e8),self.linear(ctx,'hold')))

