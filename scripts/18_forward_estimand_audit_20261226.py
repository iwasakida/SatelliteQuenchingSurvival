"""Post-hoc audit of previously reported forward cohort; no tuning or sealed test access."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parents[1]
files={'data/derived/z05_forward_survival.parquet':'d54b6a76f8e6111f41dc8c2e9447df2b6a2b9a67827dde7801149dc59b51a1eb','scripts/17_z05_forward_cohort.py':'53a70e134f3f1a6600870222f0e991688837e3f4f06138493121f44d31cabeb2','results/z05_survivor_bias_curves.csv':'744e08ddad2b7f876e7d9fa166e708b0b407d4feb0f734dbeadea4e049f73a1c'}
for path,sha in files.items(): assert hashlib.sha256((P/path).read_bytes()).hexdigest()==sha
D=pd.read_parquet(P/next(iter(files))); assert D.shape==(1974,8) and D.subfind_id_67.is_unique
assert ((D.cr_forward==0)&(D.dt_gyr<=5)).sum()==0 and D.loc[D.survived_to_z0,'cr_forward'].isin([0,1]).all()
D=D.assign(n=1,q=((D.cr_forward==1)&(D.dt_gyr<=5)).astype(int),m=((D.cr_forward==3)&(D.dt_gyr<=5)).astype(int),s=D.survived_to_z0.astype(int),sq=((D.cr_forward==1)&(D.dt_gyr<=5)&D.survived_to_z0).astype(int))
a=D.groupby('fof_id_67')[["n","q","m","s","sq"]].sum().to_numpy(); assert len(a)==640
rng=np.random.default_rng(20261226); v=a[rng.integers(len(a),size=(2000,len(a)))].sum(1)
def f(t):
 q=t[...,1]/t[...,0]; m=t[...,2]/t[...,0]; s=t[...,4]/t[...,3]; return np.stack([q,m,s,s-q],axis=-1)
point=f(a.sum(0)); ci=np.quantile(f(v),[.025,.975],axis=0); old=pd.read_csv(P/'results/z05_survivor_bias_curves.csv').iloc[-1]; np.testing.assert_allclose(point,old[['cif_quench_forward','cif_disrupt_forward','quench_prob_survivor_only','survivor_bias_diff']].to_numpy(float),atol=1e-8)
print(json.dumps(dict(input_sha256=files,estimands=['forward quench fraction <=5 Gyr','forward proxy loss <=5 Gyr','quench fraction conditional on heuristic survivor','conditional minus forward'],groups=len(a),n=len(D),replicates=2000,seed=20261226,counts=a.sum(0).tolist(),point=point.tolist(),CI95=ci.tolist(),censor_prior_to_5=0,censor_time_gyr=float(D.loc[D.cr_forward==0,'dt_gyr'].iloc[0]),survival_by_code={str(k):{str(s):int(n) for s,n in gr.survived_to_z0.value_counts().items()} for k,gr in D.groupby('cr_forward')},limitations='Heuristic tracking flag does not require satellite at z=0; loss proxy not confirmed disruption; quench not necessarily satellite; conditional and marginal estimands differ. Group bootstrap diagnostic of fixed labels, not uncertainty in classifications.'),sort_keys=True,indent=2))
