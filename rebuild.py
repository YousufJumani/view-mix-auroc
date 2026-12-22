"""Run with Python, pandas, numpy and matplotlib. Reads only aggregate audit exports."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
root=Path(__file__).resolve().parent
read=lambda name:pd.read_csv(root/'data'/(name+'.csv'))
data=read('metrics').set_index(['cohort','metric'])
co=read('cohorts'); view=read('views'); cm=read('thresholds')
bins=read('reliability'); checks=read('comparison')
assert len(checks)==8 and checks.matches_4dp.all()
assert data.index.is_unique and data.notna().all().all()
def val(c,k): return data.loc[(c,k),'estimate']
for r in checks.itertuples():
    assert np.isclose(val(r.site,r.model+'.AUROC'),r.rerun) and round(r.rerun,4)==r.historical
for s in co[co.site=='chexpert'].itertuples():
    t=view[view.split==s.split]
    assert t.images.sum()==s.images and t.positives.sum()==s.positives
for r in cm.itertuples():
    assert np.isclose(r.TP/(r.TP+r.FN),val(r.site,r.rule+'.sensitivity'))
    assert np.isclose(r.TN/(r.TN+r.FP),val(r.site,r.rule+'.specificity'))
ni,cx,fr='nih','chexpert','chexpert_frontal'
models=['base','adabn','coral','base_clahe','pool','pool_clahe']
names=['NIH baseline','AdaBN','Deep CORAL','NIH + CLAHE','Pooled','Pooled + CLAHE']
stats={}
for (site,m),b in bins.groupby(['site','model']):
    r=cm[(cm.site==site)&(cm.rule=='default')].iloc[0]
    assert b.n.sum()==r.TP+r.TN+r.FP+r.FN and np.isclose(b.n@b.observed_fraction,r.TP+r.FN)
    assert np.isclose(np.average(abs(b.mean_score-b.observed_fraction),weights=b.n),val(site,m+'.ECE10'))
    stats[site,m]=b.n@b.mean_score
for m in models:
    g=val(ni,m+'.AUROC')-val(cx,m+'.AUROC')
    assert np.isclose(val('signed_gap',m),g)
    if m!='base':
        assert np.isclose(val('signed_gap','gap_reduction_'+m),val('signed_gap','base')-g)
        for s in [ni,cx,fr]:
            assert np.isclose(val(s,m+'_minus_base.AUROC'),val(s,m+'.AUROC')-val(s,'base.AUROC'))
a=cm.set_index(['site','rule'])[['TP','FP','TN','FN']]
lat=a.loc[cx]-a.loc[fr]
assert (lat>=0).all().all() and (lat.sum(axis=1)==1039).all()
lat.to_csv(root/'lateral_counts.csv')
def pairs(s):
    t=a.loc[(s,'default')]
    return (t.TP+t.FN)*(t.TN+t.FP)
w=pairs(fr)/pairs(cx)
print('Frontal pairs, all pairs, fraction',pairs(fr),pairs(cx),w)
rows=[]
for m in models:
    total=val(cx,m+'.AUROC'); frontal=val(fr,m+'.AUROC')
    other=(total-w*frontal)/(1-w)
    assert 0<=other<=1
    rows.append([m,total,frontal,other,w*(frontal-val(fr,'base.AUROC')),total-val(cx,'base.AUROC')-w*(frontal-val(fr,'base.AUROC')),stats[cx,m]/5769,stats[fr,m]/4730,(stats[cx,m]-stats[fr,m])/1039])
df=pd.DataFrame(rows,columns=['model','all_auc','frontal_auc','pairs_with_lateral_concordance','frontal_contribution_to_delta','other_contribution_to_delta','all_mean','frontal_mean','lateral_mean'])
print(df.round(6).to_string(index=False))
df.to_csv(root/'pair_decomposition.csv',index=False)
# Inputs from the paired view run. All four comparisons use the same positive and negative images.
pairdir=root/'data'/'paired'
assert (root/'data/run.json').read_bytes()==(pairdir/'run.json').read_bytes()
pv=pd.read_csv(pairdir/'paired_views.csv').set_index('metric')
assert pv.index.is_unique and len(pv)==152 and np.isfinite(pv.values).all()
assert (pv.lower95<=pv.upper95).all()
test=view[view.split=='test'].set_index('view').loc[['frontal','lateral']]
num=np.outer(test.positives,test.images-test.positives).ravel()
assert num.sum()==pairs(cx)
shares=num/num.sum()
keys=['Fpos_Fneg','Fpos_Lneg','Lpos_Fneg','Lpos_Lneg']
assert '20261222' in (pairdir/'methods.txt').read_text()
used=set()
def point(m,k):
    key=m+'_'+k
    used.add(key)
    return pv.loc[key,'estimate']
def same(a,b): np.testing.assert_allclose(a,b,atol=2e-11,rtol=0)
parts=[]
for m in models:
    comp=np.array([point(m,k) for k in keys])
    assert (comp>=0).all() and (comp<=1).all()
    same(comp@shares,point(m,'all'))
    same(point(m,'all'),val(cx,m+'.AUROC'))
    same(comp[0],val(fr,m+'.AUROC'))
    same(point(m,'any_L'),np.average(comp[1:],weights=num[1:]))
    # Each tie-corrected concordance corresponds to an integer number of half-pairs.
    assert np.max(np.abs(2*comp*num-np.rint(2*comp*num)))<1.e-6
    for kind in ['Brier','ECE10']:
        for viewkey,site in [('frontal',fr),('all',cx)]:
            same(point(m,kind+'_'+viewkey),val(site,m+'.'+kind))
        # Subtraction of frontal bin sums recovers the lateral ECE, including empty bins.
        bm=bins[bins.model==m].copy()
        residual=(bm.n*(bm.mean_score-bm.observed_fraction)).groupby([bm.site,bm.bin_0_to_9]).sum().unstack(fill_value=0)
        same(abs(residual.loc[cx]-residual.loc[fr]).sum()/1039,point(m,'ECE10_lateral'))
        same((5769*val(cx,m+'.Brier')-4730*val(fr,m+'.Brier'))/1039,point(m,'Brier_lateral'))
        if m!='base':
            for section in ['all','frontal','lateral']:
                k=kind+'_'+section
                same(point(m,k)-point('base',k),point(m,'delta_'+k))
    if m=='base':
        ref=comp
        continue
    change=comp-ref
    for i,k in enumerate(keys):
        effect=point(m,'contribution_'+k)
        same(effect,shares[i]*change[i])
        row=pv.loc[m+'_contribution_'+k]
        parts.append([m,k,num[i],shares[i],ref[i],comp[i],change[i],effect,row.lower95,row.upper95])
    same(point(m,'delta_all'),change@shares)
    same(point(m,'delta_frontal'),change[0])
    same(point(m,'delta_lateral'),change[-1])
    same(point(m,'delta_any_L'),np.average(change[1:],weights=num[1:]))
    same(point(m,'contribution_any_L'),shares[1:]@change[1:])
    same(point(m,'delta_all_minus_delta_frontal'),shares@change-change[0])
assert used==set(pv.index)
print('Checked',len(used),'point estimates and matched the run manifests.')
decomp=pd.DataFrame(parts,columns=['method','pair','count','weight','baseline_concordance','method_concordance','difference','contribution','contribution_lower95','contribution_upper95'])
decomp.to_csv(root/'four_pair_contributions.csv',index=False)

plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#98a5af','axes.axisbelow':True,'axes.titleweight':'bold','text.color':'#162c42','axes.labelcolor':'#162c42','xtick.color':'#263e54','ytick.color':'#263e54','pdf.fonttype':42})
def save(fig,name):
    fig.savefig(root/(name+'.png'),dpi=400,facecolor='white')
    fig.savefig(root/(name+'.pdf'),facecolor='white')
    plt.close(fig)
blue,orange,green='#165486','#b14218','#087368'
fig,ax=plt.subplots(figsize=(7,2.57))
fig.subplots_adjust(left=.31,right=.95,bottom=.245,top=.85)
ax.axvline(0,color='#546779',lw=1,ls='--')
labels=['Frontal     /     Frontal','Frontal     /     Lateral','Lateral     /     Frontal','Lateral     /     Lateral','All comparisons']
for i,k in enumerate(['contribution_'+j for j in keys]+['delta_all']):
    x,lo,hi=pv.loc['adabn_'+k]
    y=[4,3,2,1,-.35][i]
    ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt='D' if i==4 else 'o',ms=6,capsize=3.3,lw=1.8,color=('#18283d' if i==4 else green if x>0 else orange))
ax.set_ylim(-.87,4.48);ax.set_yticks([4,3,2,1,-.35],labels)
ax.axhline(.325,color='#cbd4de',lw=.8)
ax.set_xlim(-.009,.018)
ax.set_xticks([-.005,0,.005,.010,.015])
ax.set_xlabel('Contribution to the overall AUROC change',labelpad=5)
ax.text(-.058,1.04,'Positive / negative view',transform=ax.transAxes,fontsize=9,ha='right',weight='bold')
ax.text(.50,1.04,'AdaBN minus baseline with 95% intervals',transform=ax.transAxes,fontsize=9,ha='center',weight='bold')
ax.grid(axis='x',color='#dfe7ec');ax.tick_params(axis='y',length=0,pad=12)
save(fig,'Figure1')
