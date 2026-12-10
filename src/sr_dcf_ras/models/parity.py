"""Compare exported CPU logits, including empty, masked and real mission states."""
import numpy as np


def compare(actor, path):
    import torch
    from .numpy_actor import NumpyActor
    from .sr_dcf_net import Actor, batch
    from ..env.mrta_env import Config, Env
    from ..env.observations import observation
    reference = Actor(actor.kind).cpu().eval()
    reference.load_state_dict(actor.state_dict())
    numpy_models = [NumpyActor(path, paired_self=x) for x in (False, True)]
    worst = 0.
    rng = np.random.default_rng(7127)
    samples = []
    for n, m in ((1,0),(1,1),(8,12),(14,28),(6,5)):
        samples.append(dict(r=rng.normal(size=(n,15)).astype("f"),
                            t=rng.normal(size=(m,26)).astype("f"),
                            e=rng.normal(size=(n,m,14)).astype("f"), mask=rng.random(m)>.15))
    env = Env(Config(n=8,m=18,topology="join"), 1850111)
    env.prepare()
    samples.extend(observation(env,i,kind=actor.kind)[1] for i in range(3))
    with torch.no_grad():
        for sample in samples:
            score = reference(*batch([sample],"cpu"))[0].numpy()
            n = len(sample["t"])
            expected = np.r_[score[:n], score[-1]]
            for model in numpy_models:
                actual = model(sample)
                error = float(np.max(np.abs(expected-actual)))
                if not np.isfinite(error):
                    raise ValueError("nonfinite exported logits")
                worst = max(worst,error)
    if worst >= 1e-5:
        raise ValueError(f"maximum absolute logit error {worst:.9g}")
    return worst
