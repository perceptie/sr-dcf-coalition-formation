"""Exploratory paired change in staging gain when the assembly window doubles."""
from hashlib import sha256
import numpy as np
from records import missions, OUTPUT

arms = ["sr_dcf", "no_staging"]
data = missions[(missions.tier == "6a") & missions.arm.isin(arms)].copy()
assert len(data) == 240 and set(data.W) == {8, 16}
assert set(data.actor_seed) == {730101, 730202, 730303}
assert data.groupby(["layout", "seed"]).scenario_sha256.nunique().eq(1).all()
assert data.groupby(["arm", "actor_seed"]).actor_sha256.nunique().eq(1).all()
cells = data.pivot(index=["layout", "seed", "actor_seed"], columns=["W", "arm"], values="C")
assert cells.shape == (60, 4) and not cells.isna().any().any()
gain = cells.xs("sr_dcf", level="arm", axis=1) - cells.xs("no_staging", level="arm", axis=1)
gain.columns = ["gain_8", "gain_16"]
gain["difference"] = gain.gain_8 - gain.gain_16
clusters = gain.groupby(["layout", "seed"]).mean().sort_index()
keys = tuple(clusters.index.tolist())
assert len(keys) == 20
# Matched resampling across both windows, within each of the two fixed layouts.
n = 10000
seed = int.from_bytes(sha256(str(("bootstrap-20261210", keys, True, n)).encode()).digest()[:8], "little")
rng = np.random.default_rng(seed)
weights = np.zeros((n, len(keys)))
for layout in sorted(set(k[0] for k in keys)):
    ids = [i for i, k in enumerate(keys) if k[0] == layout]
    assert len(ids) == 10
    weights[:, ids] = rng.multinomial(len(ids), [1/len(ids)] * len(ids), n)
bootstrap = (weights @ clusters.to_numpy()) / len(keys)
print("NumPy", np.__version__, "resamples", n, "seed", seed)
print("Contrasts", clusters.mean().to_dict())
print("Pointwise percentile intervals", np.quantile(bootstrap, [.025, .975], axis=0))
print("Positive changes", int((clusters.difference > 0).sum()), "of", len(keys))
print("Change by training seed", gain.groupby("actor_seed").difference.mean().to_dict())
out = OUTPUT / "analysis"
out.mkdir(parents=True, exist_ok=True)
clusters.to_csv(out / "windows.csv", float_format="%.10f")
