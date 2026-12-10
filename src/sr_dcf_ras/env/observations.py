"""Actor inputs are ego-centric. Privileged critic observations have a separate entry point."""
import numpy as np
FR,FT,FE=15,26,14
CRITIC_CONTEXT = 10

def observation(e,i,ablation='none',kind='SR-DCF',global_state=False,nodes_only=False):
    if global_state:
        robots=np.arange(e.n)
        tasks=np.flatnonzero((e.release<=e.t)&~e.done&~e.aborted)
        heard=np.ones(e.n,bool)
        origin=np.full(2,e.cfg.size/2)
    else:
        physically_seen=np.linalg.norm(e.pos-e.pos[i],axis=1)<=e.cfg.view_radius
        robots=np.r_[i,np.flatnonzero((physically_seen | e.comm[i]) & (np.arange(e.n)!=i))]
        tasks=np.flatnonzero(e.visible[i] & (e.status_memory[i]!=3))
        heard=e.comm[i].copy()
        origin=e.pos[i]
    if ablation=='no_intention':
        heard[:]=False
        heard[i]=True
    stage=np.where(heard[robots] & (e.lock[robots]<0),e.stage[robots],-1)
    own=(robots==i) if not global_state else np.zeros(len(robots),bool)
    r=np.zeros((len(robots),FR),np.float32)
    r[:,:2]=(e.pos[robots]-origin)/e.cfg.size
    r[:,2]=e.v[robots]/1.1
    r[:,3:3+e.cap.shape[1]]=e.cap[robots]
    r[:,8]=(stage<0)&(e.lock[robots]<0)
    if e.cfg.timeout_cooldown:
        r[:,8]*=e.available_at[robots]<=e.t
    r[:,9]=stage>=0
    r[:,10]=e.lock[robots]>=0
    for j in np.flatnonzero(e.lock[robots]>=0):
        if not global_state and not e.comm[i,robots[j]]:
            continue
        u=e.lock[robots[j]]
        con=e.bound_header(int(robots[j]))
        r[j,11]=max(0,(con['joint']+e.service[u] if con['joint'] is not None else con['start']+e.cfg.window)-e.t)/e.cfg.horizon
    # A hidden target ID cannot enter ETA features, even for a physically visible peer.
    staged=np.flatnonzero(stage>=0)
    health = e.actor_health and not global_state
    ratios = np.clip(e.speed_id.rho[robots], .25, 1) if health else np.ones(len(robots))
    r[staged,12]=e.eta[robots[staged],stage[staged]]/ratios[staged]/e.cfg.window
    r[:,13]=own
    r[:,14]=np.linalg.norm(r[:,:2],axis=1)
    nt=len(tasks)
    t=np.zeros((nt,FT),np.float32)
    t[:,:2]=(e.sites[tasks]-origin)/e.cfg.size
    t[:,2:2+e.req.shape[1]]=e.req[tasks]
    flags=stage[:,None]==tasks[None,:]
    # Residual excludes the ego's own previous bid, retaining hysteresis via a separate feature.
    peers=flags & ~own[:,None]
    count=peers.sum(0)
    residual=np.maximum(0,e.req[tasks]-peers.T.astype(int)@e.cap[robots])
    nominal=e.eta[np.ix_(robots,tasks)]
    eta=np.where(own[:,None] | flags, nominal / ratios[:,None], nominal) if health else nominal
    eu=e.eu[np.ix_(robots,tasks)]
    mean=(eta*peers).sum(0)/np.maximum(1,count)
    t[:,7:7+residual.shape[1]]=residual
    t[:,12]=count/np.maximum(1,e.K[tasks])
    t[:,13]=np.where(count,np.where(peers,eta,np.inf).min(0),0)/e.cfg.window
    t[:,14]=mean/e.cfg.window
    t[:,15]=np.where(peers,eta,0).max(0)/e.cfg.window
    t[:,16]=e.reward[tasks]/60
    t[:,17]=e.service[tasks]/5
    t[:,18]=(e.deadline[tasks]-e.t-e.service[tasks])/e.cfg.horizon
    t[:,19]=(e.t-e.release[tasks])/e.cfg.horizon
    t[:,20]=~e.open[tasks] if global_state else e.status_memory[i,tasks]==2
    if not global_state:
        t[:,21]=(e.stage[i]==tasks)
    t[:,22]=e.q[tasks]/4
    t[:,23]=e.K[tasks]/4
    if e.dag_enabled and ablation != 'no_dag_feat':
        t[:,24:] = e.workflow.features[tasks]
    if nodes_only:
        return tasks,dict(r=r,t=t)
    edge=np.zeros((len(r),nt,FE),np.float32)
    edge[:,:,0]=eta/e.cfg.window
    geodesic=np.where(nominal>0,nominal*e.v[robots,None]+.75,eu)
    edge[:,:,1]=geodesic/np.maximum(.1,eu)
    edge[:,:,2]=1-edge[:,:,0]
    edge[:,:,3]=eta<=e.cfg.window-e.cfg.buffer
    edge[:,:,4]=np.where(count,np.abs(eta-mean)/e.cfg.window,0)
    caps=e.cap[robots,None,:]
    for k,req in [(5,residual),(7,e.req[tasks])]:
        gain=np.minimum(caps,req).sum(-1)
        edge[:,:,k]=gain/np.maximum(1,req.sum(-1))
        edge[:,:,k+1]=(caps.sum(-1)-gain)/np.maximum(1,caps.sum(-1))
    edge[:,:,9]=(e.deadline[tasks]-e.t-eta-e.service[tasks])/e.cfg.horizon
    edge[:,:,10]=flags
    mask=e.open[tasks] if global_state else e.mask(i)[tasks]
    # Each prospective peer replaces its previous bid. Neither it nor ego
    # double counts itself in its marginal contribution.
    member=peers[:,:,None]
    edge_residual=np.maximum(0,e.req[tasks][None,:,:]-peers.T.astype(int)@e.cap[robots]+member*caps)
    edge_count=count[None,:]-peers
    remaining=np.maximum(0,edge_residual-caps).sum(-1)
    edge[:,:,11]=(remaining==0)&(edge_count+1>=e.q[tasks])
    available=e.lock[robots]<0
    if e.cfg.timeout_cooldown:
        available &= e.available_at[robots]<=e.t
    skill_frequency=e.cap[robots[available]].sum(0)
    weights=1/np.maximum(1,skill_frequency)
    edge[:,:,12]=(np.minimum(caps,edge_residual)*weights).sum(-1)
    pressure=(edge_count+1)/e.K[tasks]
    # The sign encodes full/overfull with remaining deficit; magnitude is pressure.
    edge[:,:,13]=np.where((edge_count+1>=e.K[tasks])&(remaining>0),-pressure,pressure)
    if kind=='SR-DCF' and not global_state and ablation!='no_intention':
        gain=np.minimum(residual,e.cap[i]).sum(-1)
        mask &= ((gain>0)|(count<e.q[tasks]))&(count<e.K[tasks])&~((count+1>=e.K[tasks])&(remaining[0]>0))
    if kind=='HeteroMRTAAdapt':
        # Euclidean AT/BT adaptation has neither map geometry nor staged contracts.
        # Earlier within-tick bids are observed intentions. Unawarded bids expire at binding.
        r[:,9]=0
        r[staged,12]=e.eu[robots[staged],stage[staged]]/e.v[robots[staged]]/e.cfg.horizon
        travel=eu/e.v[robots,None]
        t[:,13]=np.where(count,np.where(peers,travel,np.inf).min(0),0)/e.cfg.horizon
        t[:,14]=(travel*peers).sum(0)/np.maximum(1,count)/e.cfg.horizon
        t[:,15]=np.where(peers,travel,0).max(0)/e.cfg.horizon
        t[:,21]=0
        edge.fill(0)
        edge[:,:,0]=travel/e.cfg.horizon
        if not global_state:
            useful=np.minimum(residual,e.cap[i]).sum(-1)>0
            mask=(e.known_open[i,tasks]&e.overlap[i,tasks]&(useful|(count<e.q[tasks]))&(count<e.K[tasks])
                  &(e.t+travel[0]+e.service[tasks]<=e.deadline[tasks]))
    if ablation=='no_edge':
        edge.fill(0)
    if ablation=='no_staging' and not global_state:
        mask &= eta[0] <= e.cfg.window-e.cfg.buffer+1e-9
    return tasks,dict(r=r,t=t,e=edge,mask=mask)

def critic_observation(e):
    _,o=observation(e,0,global_state=True,nodes_only=True)
    staged=e.stage[(e.stage>=0)&(e.lock<0)]
    eta = e.eta[np.ix_(e.lock < 0, e.open)] / e.cfg.window
    eta = eta[np.isfinite(eta)]
    progress=np.array([e.done.mean(),max(0,1-e.t/e.cfg.horizon),
                       len(e.active),len(np.unique(staged)),
                       eta.mean() if eta.size else 0., eta.min() if eta.size else 0.,
                       e.cfg.window/16, e.cfg.mode=='AT', e.cfg.scarce,
                       np.isfinite(e.cfg.view_radius)],np.float32)
    return o['r'],o['t'],progress

