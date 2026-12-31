"""Step 7 analysis: three planned hypotheses (6 exact Wilcoxon tests each, Holm), outcomes, checks. Reads step7/runs, layouts 9000-9029."""
import os,sys; sys.path.insert(0,os.path.join(os.getcwd(),'paper/scripts'))
from independent_check import holm,exact_wilcoxon,F,W
import glob,numpy as np,pandas as pd
from scipy import stats
d=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(W+'step7/runs/*.csv'))],ignore_index=True); d=d[d.layout_seed<9030]
n=d.groupby(['cond','arm','family','seed']).size(); assert len(n)==18*60 and (n==30).all() and len(d)==32400,(len(n),len(d))
assert not d.duplicated(['cond','arm','family','seed','layout_seed']).any() and d.outcome.isin(['success','collision','timeout']).all() and (d[d.arm=='none'].fallback_steps==0).all() and (d[d.outcome=='timeout'].steps==600).all()
O=('success','collision','timeout')
per={o:d.assign(x=d.outcome.eq(o)).groupby(['cond','arm','family','seed']).x.mean().groupby(['cond','arm','seed']).mean()*100 for o in O}
out=pd.DataFrame({o:per[o].groupby(['cond','arm']).mean() for o in O}); sd=pd.DataFrame({o:per[o].groupby(['cond','arm']).std() for o in O})
C=('delay100','delay200','weak'); rows=[]
for h,a,b,st in(('H17','informed','planner','planned'),('H18','planner_long','planner','planned'),('H19','informed_long','informed','planned')):
    for c in C:
        for o in O[:2]:
            x=(per[o][c,a]-per[o][c,b]).values;p,r,k=exact_wilcoxon(x);q=stats.t(9).ppf(.975)*x.std(ddof=1)/10**.5;rows.append([h,c,o,x.mean(),x.mean()-q,x.mean()+q,r,k,p])
T=pd.DataFrame(rows,columns='h cond out diff lo hi r n p'.split());T['holm']=T.groupby('h').p.transform(lambda p:holm(p.values))
D=[]
for c,a in((c,a) for c in C+('nominal',) for a in('planner','planner_long','informed','informed_long') if (c,a) in out.index):
    for o in O[:2]:
        x=(per[o][c,a]-per[o][c,'none']).values;q=stats.t(9).ppf(.975)*x.std(ddof=1)/10**.5;D.append([c,a,o,x.mean(),x.mean()-q,x.mean()+q,int((x>0).sum())])
for o in O:
    x=(per[o]['nominal','planner_long']-per[o]['nominal','planner']).values;q=stats.t(9).ppf(.975)*x.std(ddof=1)/10**.5;D.append(['nominal','long-planner',o,x.mean(),x.mean()-q,x.mean()+q,int((x>0).sum())])
D=pd.DataFrame(D,columns='cond arm out diff lo hi npos'.split())
fam=d.groupby(['cond','arm','family']).outcome.value_counts(normalize=True).unstack(fill_value=0).mul(100)[list(O)]
tk=d.groupby(['cond','arm'])[['fallback_steps','steps']].sum().assign(s=lambda t:t.fallback_steps/t.steps*100).s
if __name__=='__main__':
    pd.set_option('display.width',200);print(out.round(1).to_string());print(sd.round(1).to_string());print(T.round(3).to_string());print(D.round(1).to_string());print(fam.round(1).to_string());print(tk.round(1).to_string())
    T.to_csv(W+'step7/hypotheses.csv',index=False);out.join(sd,rsuffix='_sd').reset_index().to_csv(W+'step7/outcomes.csv',index=False);fam.reset_index().to_csv(W+'step7/outcomes_by_environment.csv',index=False);D.to_csv(W+'step7/descriptive_differences.csv',index=False)
