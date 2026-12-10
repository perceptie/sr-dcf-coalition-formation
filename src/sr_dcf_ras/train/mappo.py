"""Paired-scenario MAPPO with per-decision GAE and a centralized value function."""
import numpy as np
import torch

from ..env.mrta_env import GAMMA
from ..models.sr_dcf_net import batch, critic_batch


def advantages(critic, episodes, device):
    states = [s for e in episodes for s in e["states"]]
    with torch.no_grad():
        values = np.concatenate([critic(*critic_batch(states[i:i+512], device)).cpu().numpy()
                                 for i in range(0, len(states), 512)])
    returns, actor_advantages = [], []
    offset = 0
    for episode in episodes:
        length = len(episode["states"])
        v = values[offset:offset+length]
        adv = np.empty_like(v)
        running = 0.
        for t in reversed(range(length)):
            next_v = v[t+1] if t+1 < length else 0.
            running = episode["rewards"][t]/30 + GAMMA*next_v - v[t] + GAMMA*.95*running
            adv[t] = running
        actor_advantages.extend(adv[r[0]] for r in episode["records"])
        returns.extend(adv + v)
        offset += length
    scores = np.asarray(actor_advantages, np.float32)
    if scores.size:
        scores = (scores - scores.mean())/(scores.std()+1e-6)
    return states, np.asarray(returns, np.float32), scores


def optimize(actor, critic, optimizer, episodes, rng, *, minibatch=512, microbatch=64,
             epochs=2, target_kl=.025, entropy_coef=.005, scaler=None):
    # Accumulate full logical minibatch gradients before *one* clip and Adam step.
    device = next(actor.parameters()).device
    if scaler is None:
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda", init_scale=64.)
    states, returns, advantages_ = advantages(critic, episodes, device)
    records = [r for e in episodes for r in e["records"]]
    params = [*actor.parameters(), *critic.parameters()]
    if not records:
        raise RuntimeError("rollout has no discretionary decisions")
    observations = [r[1] for r in records]
    packed = batch(observations, device, edge_dtype=np.float16 if device.type=="cuda" else np.float32)
    nr = np.asarray([len(o["r"]) for o in observations])
    nt = np.asarray([len(o["t"]) for o in observations])
    actions = torch.as_tensor([r[2] for r in records], device=device)
    behavior = torch.as_tensor([r[3] for r in records], device=device)
    actor_adv = torch.from_numpy(advantages_).to(device)
    central = critic_batch(states, device)
    value_returns = torch.from_numpy(returns).to(device)
    sums = torch.zeros(5, device=device)
    actor_count = critic_count = 0
    for epoch in range(1, epochs+1):
        order = rng.permutation(len(records))
        # Band by visible task count to avoid computing attention over masked padding.
        # Randomize ties and the order of complete minibatches every epoch.
        order = order[np.argsort((nt[order]+3)//4,kind="stable")]
        chunks = [order[k:k+minibatch] for k in range(0,len(order),minibatch)]
        chunks = [chunks[k] for k in rng.permutation(len(chunks))]
        value_order = rng.permutation(len(states))
        epoch_kl = torch.zeros((), device=device)
        for start in range(0, max(len(records),len(states)), minibatch):
            index = start//minibatch
            ids = chunks[index] if index < len(chunks) else []
            value_ids = value_order[start:start+minibatch]
            optimizer.zero_grad(set_to_none=True)
            for k in range(0, len(ids), microbatch):
                selected = ids[k:k+microbatch]
                ix = torch.as_tensor(selected, device=device)
                n, m = int(nr[selected].max()),int(nt[selected].max())
                r,t,e,rm,tm,mask = packed
                inputs = [z.index_select(0,ix) for z in (r[:,:n], t[:,:m], e[:,:n,:m],
                                                          rm[:,:n], tm[:,:m], mask[:,:m])]
                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    logits = actor(*inputs)
                probs = logits.log_softmax(-1)
                logp = probs[torch.arange(len(ix),device=device),actions[ix]]
                old = behavior[ix]
                adv = actor_adv[ix]
                ratio = (logp-old).exp()
                pg = -torch.minimum(ratio*adv, ratio.clamp(.8,1.2)*adv).sum()
                entropy = -(probs.exp()*probs).sum()
                scaler.scale((pg-entropy_coef*entropy)/len(ids)).backward()
                with torch.no_grad():
                    kl = (ratio-1-(logp-old)).sum()
                    sums[:4] += torch.stack([pg, entropy, ((ratio-1).abs()>.2).sum(), kl])
                    epoch_kl += kl
                actor_count += len(ix)
            if len(value_ids):
                cx = torch.as_tensor(value_ids,device=device)
                v = critic(*(z.index_select(0,cx) for z in central))
                loss = .5*(v-value_returns[cx]).square().mean()
                scaler.scale(loss).backward()
                sums[4] += loss.detach()*len(value_ids)
                critic_count += len(value_ids)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, .5, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
        if epoch_kl.item()/len(records) > target_kl:
            break
    metrics = dict(zip(("policy_loss","entropy","clip_fraction","kl","value_loss"),
                       (sums.cpu().numpy()/np.array([actor_count]*4+[critic_count])).tolist(),strict=True))
    if not np.isfinite(list(metrics.values())).all():
        raise FloatingPointError(metrics)
    return dict(metrics, epochs_run=epoch, decisions=len(records))
