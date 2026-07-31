#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from scipy.stats import mannwhitneyu

def parse_args():
    p=argparse.ArgumentParser(); p.add_argument('--joint',required=True,type=Path); p.add_argument('--outdir',required=True,type=Path); return p.parse_args()
def main():
    args=parse_args(); args.outdir.mkdir(parents=True,exist_ok=True)
    cols=['data_source_group','activity_mask','activity_label','affinity_mask','affinity_conflict','affinity_median']
    df=pd.read_csv(args.joint,usecols=cols,low_memory=False); df['affinity_median']=pd.to_numeric(df['affinity_median'],errors='coerce')
    use=df[df['data_source_group'].eq('CTD_AND_AFFINITY')&df['activity_mask'].eq(1)&df['activity_label'].isin(['ACTIVATOR','INHIBITOR'])&
        df['affinity_mask'].eq(1)&df['affinity_conflict'].eq(0)&np.isfinite(df['affinity_median'])].copy()
    order=['INHIBITOR','ACTIVATOR']; groups=[use.loc[use['activity_label'].eq(x),'affinity_median'].to_numpy() for x in order]
    if any(len(x)==0 for x in groups): raise ValueError({n:len(v) for n,v in zip(order,groups)})
    U,pv=mannwhitneyu(groups[0],groups[1],alternative='two-sided'); n0,n1=len(groups[0]),len(groups[1]); cliffs_delta=float(2*U/(n0*n1)-1)
    desc=[]
    for name,values in zip(order,groups):
        q1,med,q3=np.quantile(values,[.25,.5,.75]); desc.append({'label':name,'n':len(values),'median':med,'q1':q1,'q3':q3,'iqr':q3-q1})
    result={'n_overlap_directional_affinity':int(n0+n1),'mann_whitney_U':float(U),'p_value':float(pv),'cliffs_delta':cliffs_delta,'groups':desc,
        'note':'Descriptive test only; model value is determined by out-of-fold regression ablation.'}
    with open(args.outdir/'stage0_directional_affinity_test.json','w',encoding='utf-8') as f: json.dump(result,f,ensure_ascii=False,indent=2)
    pd.DataFrame(desc).to_csv(args.outdir/'group_summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(5.4,4.2)); ax.boxplot(groups,labels=order,showfliers=False); ax.set_ylabel('Affinity')
    ax.set_title(f'Mann–Whitney p={pv:.2e}, Cliff delta={cliffs_delta:.3f}'); fig.tight_layout(); fig.savefig(args.outdir/'affinity_by_direction_boxplot.png',dpi=300)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
