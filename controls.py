from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
folder=root/'data/repeat'
for file in ['paired_views.csv','methods.txt','run.json']:
 assert (folder/file).read_bytes()==(root/'data/paired'/file).read_bytes()
pv=pd.read_csv(folder/'paired_views.csv',index_col=0)
d=pd.read_csv(folder/'results.csv')
key=['adaptation','n','seed']
idx=pd.MultiIndex.from_product([['mixed','frontal'],[2496,2500],range(42,47)],names=key)
assert len(d)==20 and not d.duplicated(key).any() and d.device.eq('cuda').all()
d=d.set_index(key).loc[idx]
assert np.isfinite(d.values[:,1:].astype(float)).all()
for k,m,count in [('all','all',4084*1685),('front','Fpos_Fneg',3532*1198),('lat','Lpos_Lneg',552*487),('Brier','Brier_all',None)]:
 assert d[k].between(0,1).all()
 np.testing.assert_allclose(d[k]-d['delta_'+k],pv.at['base_'+m,'estimate'],atol=1e-12,rtol=0)
 if count:
  doubled=d[k]*count*2
  np.testing.assert_allclose(doubled,doubled.round(),atol=1e-6,rtol=0)
np.testing.assert_allclose(d.contrast,d.delta_all-d.delta_front,atol=1e-12,rtol=0)
metrics=['delta_all','delta_front','delta_lat','delta_Brier','contrast']
groups=d[metrics].groupby(level=[0,1],sort=False)
groups.agg(['mean','min','max']).to_csv(root/'control_summary.csv')
groups.mean().to_csv(root/'means.csv')
effect=d.xs(2500,level=1)[metrics]-d.xs(2496,level=1)[metrics]
effect.to_csv(root/'short_batch.csv')
print('Verified 20 controls against original baseline and matching paired export.')
print(groups.mean().to_string())
print('Largest absolute paired shift',effect.abs().max())
print('Range of contrasts',d.contrast.min(),d.contrast.max())
print('positive all / frontal / lateral / Brier',d[metrics].gt(0).sum())
fig,ax=plt.subplots(figsize=(7.25,3.35))
fig.subplots_adjust(left=.225,right=.965,bottom=.2,top=.86)
ax.axvline(0,color='#748592',ls='--',lw=1)
for i,((kind,n),group) in enumerate(groups):
 for j,row in enumerate(group.itertuples()):
  y=3-i+.15*(2-j)
  ax.plot([row.delta_front,row.delta_all],[y,y],lw=1,color='#9daeb7')
  for x,marker,c,name in [(row.delta_front,'s','#b4481d','Frontal test'),(row.delta_all,'o','#076960','All-view test')]:
   ax.plot(x,y,marker,color=c,ms=4,label=name if i==j==0 else None)
ax.set_yticks([3,2,1,0],['Mixed   2,496','Mixed   2,500','Frontal   2,496','Frontal   2,500'])
ax.set_xlim(-.010,.008)
ax.set_xticks([-.008,-.004,0,.004,.008])
ax.set_xlabel('AUROC change from the NIH baseline')
ax.grid(axis='x',alpha=.16)
ax.spines[['top','right','left']].set_visible(False)
ax.tick_params(axis='y',length=0,pad=8)
ax.legend(loc='lower center',bbox_to_anchor=(.48,1),ncol=2,frameon=False)
ax.text(-.045,1.046,'Adaptation set',ha='right',transform=ax.transAxes,weight='bold',fontsize=10)
for e in ['pdf','png']:fig.savefig(root/('Figure3.'+e),dpi=350)
