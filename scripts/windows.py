"""Exploratory paired change in staging gain when the assembly window doubles."""
from hashlib import sha256
from seed_blocks import blocks
import numpy as np
import pandas as pd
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
# Draw the two layouts with the same test seed together.
x,bootstrap=blocks(clusters)
assert x.shape==(10,3) and bootstrap.shape==(10000,3)
print("NumPy",np.__version__,"blocks",len(x),"resamples",len(bootstrap))
print("Contrasts", clusters.mean().to_dict())
print("Pointwise percentile intervals", np.quantile(bootstrap, [.025, .975], axis=0))
print("Positive changes", int((clusters.difference > 0).sum()), "of", len(keys))
print("Change by training seed", gain.groupby("actor_seed").difference.mean().to_dict())
out = OUTPUT / "analysis"
out.mkdir(parents=True, exist_ok=True)
clusters.to_csv(out / "windows.csv", float_format="%.10f")
# Keep the original sensitivity analysis in the same file. Under that
# design the two fixed layouts were resampled independently.
n=len(bootstrap)
seed=int.from_bytes(sha256(str(("bootstrap-20261210",keys,True,n)).encode()).digest()[:8],"little")
rng=np.random.default_rng(seed)
weights=np.zeros((n,len(keys)))
for layout in sorted({k[0] for k in keys}):
    ids=[i for i,k in enumerate(keys) if k[0]==layout]
    assert len(ids)==10
    weights[:,ids]=rng.multinomial(len(ids),[1/len(ids)]*len(ids),n)
stratified=np.quantile(weights @ clusters.to_numpy()/len(keys),[.025,.975],axis=0)
print("Earlier layout-stratified intervals",seed,stratified)
ci=np.quantile(bootstrap,[.025,.975],axis=0)
pd.DataFrame({"outcome": clusters.columns, "estimate": clusters.mean().to_numpy(),
              "lo": ci[0], "hi": ci[1], "stratified_lo":stratified[0], "stratified_hi":stratified[1]}).to_csv(out / "window_intervals.csv",index=False,float_format="%.10f")
