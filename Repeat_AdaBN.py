# Paste after the supplied audit setup and scoring cells. Requires authorized CheXpert train AND test images.
# This optional experiment does not replace the reported checkpoints.
import copy, time
def run_controls():
    if not {'frames','scores','nets','CHEX','tf','relpath','OUT','torch','DataLoader','Dataset','Image','device'} <= set(globals()):
        raise RuntimeError("Run Analysis.ipynb through model scoring in this session first.")
    train,test=frames['chexpert','train'],frames['chexpert','test']
    assert not set(train.patient_id)&set(test.patient_id)
    assert len(train)==26702 and len(test)==5769 and test.index.equals(scores['chexpert'].index)
    assert np.isclose(roc_auc_score(test.cardiomegaly,scores['chexpert'].base),.791984933605,atol=.0001)
    samples={(seed,view): (train if view=='mixed' else train[train.view_group=='frontal']).sample(n=2500,random_state=seed).image_path.tolist()
             for seed in [42,43,44,45,46] for view in ['mixed','frontal']}
    paths=set(test.image_path).union(*samples.values())
    missing=sum(not (CHEX/relpath(p)).is_file() for p in paths)
    if missing:raise FileNotFoundError(f"{missing} required files missing. Use the full authorized CheXpert directory, including train images. The audit ZIP option only restored test images.")
    class Images(Dataset):
        def __init__(self,paths): self.paths=list(paths)
        def __len__(self):return len(self.paths)
        def __getitem__(self,i):
            with Image.open(CHEX/relpath(self.paths[i])) as im:return tf(im.convert('RGB'))
    y=test.cardiomegaly.to_numpy()
    f=test.view_group.eq('frontal').to_numpy()
    def stats(p):
        v={key:roc_auc_score(y[m],p[m]) for key,m in [('all',np.ones(len(y),bool)),('front',f),('lat',~f)]}
        v['Brier']=np.mean((p-y)**2)
        return v
    base=stats(scores['chexpert'].base.to_numpy())
    out=Path(OUT)/('adaptation_controls_'+time.strftime('%Y%m%d_%H%M%S'))
    out.mkdir()
    results=[]
    with torch.no_grad():
        for (seed,view),paths in samples.items():
            order=np.random.default_rng(seed).permutation(len(paths))
            for n in (2496,2500):
                model=copy.deepcopy(nets['base']).eval()
                for layer in model.modules():
                    if isinstance(layer,torch.nn.BatchNorm2d):
                        layer.reset_running_stats()
                        layer.momentum=None
                        layer.train()
                for x in DataLoader(Images([paths[i] for i in order[:n]]),batch_size=32,shuffle=False):
                    model(x.to(device))
                model.eval()
                assert all(torch.equal(a,b) for a,b in zip(model.parameters(),nets['base'].parameters()))
                pred=torch.cat([model(x.to(device)).flatten().sigmoid().cpu() for x in DataLoader(Images(test.image_path),batch_size=32,shuffle=False)]).numpy().astype(float)
                rec=dict(seed=seed,adaptation=view,n=n,device=str(device))
                for key,val in stats(pred).items():
                    rec[key]=val
                    rec['delta_'+key]=val-base[key]
                rec['contrast']=rec['delta_all']-rec['delta_front']
                results.append(rec)
                pd.DataFrame(results).to_csv(out/'results.csv',index=False)
                print(seed,view,n,round(rec['contrast'],5))
                del model
    print(pd.DataFrame(results).groupby(['adaptation','n']).contrast.agg(['mean','min','max']))
    print('Aggregate results saved in',out)
run_controls()
