"""Standalone checks on aggregates and independent tests of the actual notebook functions."""
import os,sys,subprocess,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
root=Path(__file__).resolve().parent
os.chdir(root)
if not __debug__: raise RuntimeError("Use standard Python with assertions enabled")
for script in ['pools.py','rebuild.py','sensitivity.py','controls.py']:subprocess.run([sys.executable,script],check=True)
cells=json.load(open('Analysis.ipynb'))['cells']
code=lambda i: ''.join(cells[i]['source'])
for c in cells:
 if c['cell_type']=='code': compile(''.join(c['source']),'cell','exec')
exec(code(10))
exec(code(15).split('def export_view_results')[0])
rng=np.random.default_rng(404)
for rep in range(50):
 n=160
 y=rng.integers(2,size=n)
 s=rng.integers(11,size=n)/10
 f=rng.random(n)<.65
 g=np.repeat(np.arange(40),4)
 w=rng.integers(4,size=40)[g].astype(float)
 ix=np.repeat(np.arange(n),w.astype(int))
 u,t=y[ix],s[ix]
 ece=sum(abs((t-u)[np.minimum((10*t).astype(int),9)==j].sum()) for j in range(10))/len(ix)
 np.testing.assert_allclose(prepared(y,s)(w),[roc_auc_score(u,t),average_precision_score(u,t),np.mean((t-u)**2),ece],atol=1e-12)
 count,win=pair_groups(y,s,f)(w)
 for k,(a,b) in enumerate([(f,f),(f,~f),(~f,f),(~f,~f)]):
  pos=t[(u==1)&a[ix]]
  neg=t[(u==0)&b[ix]]
  diff=pos[:,None]-neg
  assert count[k]==diff.size and win[k]==(diff>0).sum()+.5*(diff==0).sum()
 np.testing.assert_allclose(roc_auc_score(u,.45*t+.55*f[ix]),(win[0]+count[1]+win[3])/count.sum())
 if rep==0:
  d=pd.DataFrame(dict(patient_id=g,view_group=np.where(f,'frontal','lateral'),cardiomegaly=y))
  scores=pd.DataFrame({m:rng.integers(21,size=n)/20 for m in ['base','adabn','pool','coral','base_clahe','pool_clahe']})
  results=paired_view_analysis(d,scores,b=60,seed=100)
  rr=np.random.default_rng(100)
  draws=[]
  for j in range(60):
   ii=(4*rr.integers(0,40,size=(40,1))+np.arange(4)).ravel()
   def delta(q):return roc_auc_score(y[q],scores.adabn.values[q])-roc_auc_score(y[q],scores.base.values[q])
   draws.append(delta(ii)-delta(ii[f[ii]]))
  np.testing.assert_allclose(np.percentile(draws,[2.5,97.5]),results.loc['adabn_delta_all_minus_delta_frontal',['lower95','upper95']])
print("50 tied-score and cluster-weight trials plus 60 resampled contrasts passed")
pv=pd.read_csv('data/paired/paired_views.csv',index_col=0).estimate
pp=np.array([3532,552]);nn=np.array([1198,487])
counts=np.outer(pp,nn).ravel()
assert list(counts)==[4231336,1720084,661296,268824]
weights=counts/counts.sum()
keys=['Fpos_Fneg','Fpos_Lneg','Lpos_Fneg','Lpos_Lneg']
controls=[]
for m in ['base','adabn']:
 c=np.array([pv[m+'_'+k] for k in keys])
 np.testing.assert_allclose(c@weights,pv[m+'_all'])
 controls.append([m,c@weights,c[0],c[3],weights@[c[0],1,0,c[3]],weights@[.5,1,0,.5]])
z=pd.DataFrame(controls,columns=['method','observed','frontal','lateral','fixed_cross_order','view_only'])
print(z.to_string(index=False));print(z.iloc[1,1:]-z.iloc[0,1:])
z.to_csv('rank_controls.csv',index=False)
t=pd.read_csv('data/thresholds.csv').query("site=='chexpert'").set_index('rule')
assert (t.TP+t.FN==4084).all() and (t.FP+t.TN==1685).all()
a=pd.read_csv('errors.csv').query("site=='chexpert'").set_index('model').drop(columns='site')
delta=a.loc['adabn']-a.loc['base']
print("Mean bias fraction",delta.bias_squared/delta.Brier)
print("PASS. No inference, checkpoint inspection or original patient-level bootstrap was run here.")
