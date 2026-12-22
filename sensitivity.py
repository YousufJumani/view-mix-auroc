from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
root=Path(__file__).resolve().parent
parts=pd.read_csv(root/'four_pair_contributions.csv')
v=pd.read_csv(root/'data/views.csv').query("split=='test'").set_index("view")
pos=v.positives
neg=v.images-pos
x0=pos.lateral/pos.sum()
y0=neg.lateral/neg.sum()
d=parts[parts.method=='adabn'].set_index('pair').loc[['Fpos_Fneg','Fpos_Lneg','Lpos_Fneg','Lpos_Lneg'],'difference'].values.reshape(2,2)
def gain(x,y):
    return (1-x)*((1-y)*d[0,0]+y*d[0,1])+x*((1-y)*d[1,0]+y*d[1,1])
xstar=-gain(0,y0)/(gain(1,y0)-gain(0,y0))
x=np.unique(np.r_[np.linspace(0,.25,101),x0,xstar])
assert np.isclose(gain(x0,y0),parts.query("method=='adabn'").contribution.sum())
pd.DataFrame(dict(lateral_positive_share=x,lateral_negative_share=y0,change=gain(x,y0))).to_csv(root/'mix.csv',index=False)
print(x0,y0,xstar,gain(0,y0),gain(.05,y0),gain(.2,y0))
fig,ax=plt.subplots(figsize=(7.5,3.25),layout='constrained')
ax.axhline(0,color='#566476',lw=.9)
ax.plot(x,gain(x,y0),lw=2.4,color='#126969')
for a,b,txt,offset in [(xstar,0,'Break-even mix',(-25,32)),(x0,gain(x0,y0),'Observed mix',(25,-53))]:
 ax.scatter(a,b,color='#b84419',zorder=5,s=37)
 ax.annotate(f'{txt}\n{a:.2%}   ({b:+.4f})',(a,b),xytext=offset,textcoords="offset points",bbox=dict(fc="white",ec="none",pad=1),fontsize=9,color='#1c3747',arrowprops=dict(arrowstyle='-',color='#b84419'))
ax.set(xlabel='Lateral share among positive images',ylabel='Change in AUROC',xlim=(0,.25))
ax.xaxis.set_major_formatter(PercentFormatter(1,0))
ax.spines[['right','top']].set_visible(False)
ax.grid(axis='y',alpha=.17)
for ext in ('png','pdf'):fig.savefig(root/('Figure2.'+ext),dpi=320)
bins=pd.read_csv(root/'data/reliability.csv')
m=pd.read_csv(root/'data/metrics.csv').set_index(['cohort','metric'])
out=[]
for site in ['nih','chexpert','chexpert_frontal']:
 for model in ['base','adabn','coral','base_clahe','pool','pool_clahe']:
  t=bins[(bins.site==site)&(bins.model==model)]
  avg=np.average(t.mean_score,weights=t.n)
  f=np.average(t.observed_fraction,weights=t.n)
  bs=m.loc[(site,model+'.Brier'),'estimate']
  bias=(avg-f)**2
  assert bs>=bias
  out.append([site,model,f,avg,bs,bias,bs-bias,1-bs/(f*(1-f))])
r=pd.DataFrame(out,columns=['site','model','positive_fraction','mean_score','Brier','bias_squared','residual_variance','skill_vs_sample_mean'])
r.to_csv(root/'errors.csv',index=False)
print(r.iloc[6:12].round(5).to_string())
