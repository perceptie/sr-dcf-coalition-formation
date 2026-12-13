"""Exploratory window contrast. Read the original kinematic executions.

Each test seed is one bootstrap cluster, including all maps, loads,
demand modes, checkpoints, policies and windows. The mean over the
three checkpoints is conditional on these fitted policies.
"""
import gzip
import json
import numpy as np
import pandas as pd
from records import OUTPUT, A, a, pa, ROOT
from hashlib import sha256

SEED = [20261210,20,515]
R = 10000
FAMILIES = ("sr_dcf", "no_staging")
KEY = ["seed", "layout", "mode", "m"]
LEVELS = KEY + ["window", "model", "actor"]
FIELDS = {"C": "completed", "N0": "never_awarded", "Nf": "attempted_unfinished",
          "TO": "assembly_timeouts", "D": "fleet_distance",
          "free": "staging_or_idle_distance", "occupied": "reserved_robot_seconds"}


def observations():
    with gzip.open(A / "raw/tier1.jsonl.gz", "rt") as src:
        for x in map(json.loads, src):
            c, p, r = x["case"], x["method"], x["metrics"]
            if c["suite"] != "A" or p["family"] not in FAMILIES:
                continue
            assert p["setting"] == "oracle" and c["scarce"] == (c["m"] == 24)
            yield dict(**{k: c[k] for k in KEY + ["window"]},
                       model=p["seed"], actor=p["family"], scenario=x["scenario_sha256"],
                       weights=x["checkpoint_sha256"], **{k: r[v] for k,v in FIELDS.items()})


def compute():
    df = pd.DataFrame(observations()).sort_values(LEVELS)
    assert df.set_index(LEVELS).index.is_unique and not df.isna().any().any()
    assert set(df.window)=={8,16} and set(df.model)=={730101,730202,730303}
    assert set(df.seed)==set(range(4001,4021)) and set(df.m)=={12,24}
    assert set(df["mode"])=={"BT","AT"} and df.layout.nunique()==4
    assert len(df)==320*2*2*3 and df.groupby(KEY).scenario.nunique().eq(1).all()
    assert df.groupby(["model","actor"]).weights.nunique().eq(1).all()
    for (seed,family),g in df.groupby(["model","actor"]):
        model=ROOT/"models"/family/str(seed)/"best_actor.npz"
        assert g.weights.iloc[0]==sha256(model.read_bytes()).hexdigest()
    assert df.C.add(df.N0).add(df.Nf).eq(df.m).all()
    assert (df.D >= df.free-1e-8).all() and (df.free >= 0).all()
    df["bound"] = df.D - df.free
    cols = list(FIELDS)+["bound"]
    for fam in FAMILIES:
        obs=df[df.actor==fam].mean(numeric_only=True)
        stored=a.loc[1,"A",fam]
        for k,j in zip(("C","N0","Nf","TO","D","occupied"),("C","N0","Nf","TO","Dist","C_occ")):
            np.testing.assert_allclose(obs[k],stored[j],rtol=1e-10)
    # A common weight vector keeps comparisons paired, including across windows.
    rng=np.random.default_rng(SEED)
    ids=rng.integers(20,size=(R,20))
    w=np.zeros((R,20))
    np.add.at(w,(np.repeat(np.arange(R),20),ids.ravel()),1)
    w/=20
    means=df.groupby(["seed","window","actor"])[cols].mean()
    assert means.shape==(80,8)
    rows=[]
    def record(window,label,matrix):
        assert np.array_equal(matrix.index,np.arange(4001,4021))
        lo,hi=np.quantile(w @ matrix.to_numpy(),[.025,.975],axis=0)
        for i,k in enumerate(cols):
            rows.append([window,label,k,matrix[k].mean(),lo[i],hi[i],(matrix[k]>0).sum()])
    changes={}
    for window in (8,16):
        frame=means.xs(window,level="window")
        left,right=[frame.xs(f,level="actor") for f in FAMILIES]
        changes[window]=left-right
        for fam,matrix in zip((*FAMILIES,"gain"),(left,right,left-right)):
            record(window,fam,matrix)
    cross=changes[8]-changes[16]
    record("8-16","difference",cross)
    # An operational choice that changes both the policy and the window.
    short=means.xs((8,"sr_dcf"),level=["window","actor"])
    long=means.xs((16,"no_staging"),level=["window","actor"])
    record("8-16","joint_choice",short-long)
    pooled=(changes[8]+changes[16])/2
    q=pa.loc[1,"A","ablation","C","sr_dcf","no_staging"]
    np.testing.assert_allclose([pooled.C.mean(),*np.quantile(w@pooled.C,[.025,.975])],
                               [q.effect,q.lo95,q.hi95],rtol=0,atol=1e-10)
    for m in (12,24):
        for mode in ("AT","BT"):
            subset=df[(df.m==m)&(df["mode"]==mode)]
            for window in (8,16):
                z=subset[subset.window==window].groupby(["seed","actor"])[cols].mean()
                record(window,mode+str(m),z.xs(FAMILIES[0],level="actor")-z.xs(FAMILIES[1],level="actor"))
    assert np.allclose(cross.C,-cross.N0-cross.Nf)
    assert np.allclose(cross.D,cross.free+cross.bound)
    return means,pd.DataFrame(rows,columns=["window","contrast","outcome","estimate","lo","hi","positive_seeds"])


if __name__=="__main__":
    units,results=compute()
    out=OUTPUT/"analysis"
    out.mkdir(exist_ok=True,parents=True)
    units.to_csv(out/"approach_units.csv",float_format="%.10f")
    results.to_csv(out/"approach.csv",index=False,float_format="%.10f")
    print("Matched scenario pairs: 320. Seed clusters: 20. Bootstrap:",SEED,R)
    print(results[results.contrast.isin(["gain","difference"])].round(4).to_string(index=False))
