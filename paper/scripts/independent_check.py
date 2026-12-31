"""Independent recomputation of every table from the raw episode files (does not import the project's analysis code)."""
import glob, numpy as np, pandas as pd, itertools, json
from scipy import stats
import os; W=os.getcwd()+'/'   # run from the folder that holds step1 ... step7
F=["clutter","corridor","deadend","moving","slip","low"]
def holm(p):
    p=np.asarray(p,float); m=len(p); o=np.argsort(p,kind='stable'); a=np.empty(m); r=0
    for k,i in enumerate(o):
        r=max(r,min(1,(m-k)*p[i])); a[i]=r
    return a
def exact_wilcoxon(d):
    """exact two-sided signed-rank p by enumeration, zeros dropped, average ranks for ties"""
    d=np.round(d,6); d=d[d!=0]; n=len(d)
    if n==0: return 1.0,0.0,0
    rk=stats.rankdata(np.abs(d)); wp=rk[d>0].sum(); T=rk.sum()
    s=np.array([sum(r for r,b in zip(rk,bits) if b) for bits in itertools.product((0,1),repeat=n)])
    p=np.mean(np.abs(s-T/2)>=abs(wp-T/2)-1e-9)
    return float(p),float((2*wp-T)/T),n
def rd(g): return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(W+g))],ignore_index=True)
s4=rd('step4/runs/long_*.csv'); s5=rd('step5/runs/*.csv'); r5=rd('step5/retest/*.csv')
fz=pd.read_csv(W+'step6/frozen_episodes.csv'); inf=pd.read_csv(W+'step6/informed_episodes.csv'); lr=pd.read_csv(W+'step6/learning_episodes.csv')
def tab(d,by): 
    t=d.groupby(by).outcome.value_counts(normalize=True).unstack(fill_value=0).mul(100)
    return t.reindex(columns=['success','collision','timeout'],fill_value=0)
def share(d,o): return d.outcome.eq(o).groupby([d.family,d.seed]).mean()*100
def cmp(name,A,B,eq=False,fams=F):
    rows=[]
    for o in('success','collision'):
        a,b=share(A,o),share(B,o)
        for f in fams:
            d=(a.loc[f].sort_index()-b.loc[f].sort_index()).values; assert len(d)==10
            p,r,n=exact_wilcoxon(d); rows.append([name,o,f,a.loc[f].mean(),b.loc[f].mean(),d.mean(),r,n,p,d])
    T=pd.DataFrame(rows,columns='cmp out fam A B diff r n p d'.split()); T['holm']=holm(T.p)
    if eq:
        S=T[T.out=='success']; pt=[];ci=[]
        for d in S.d:
            se=d.std(ddof=1)/np.sqrt(10); t=stats.t(9); pt.append(max(t.sf((d.mean()+5)/se),t.cdf((d.mean()-5)/se))); ci.append((d.mean()-t.ppf(.95)*se,d.mean()+t.ppf(.95)*se))
        T.loc[S.index,'tost']=holm(pt); T.loc[S.index,'lo']=[c[0] for c in ci]; T.loc[S.index,'hi']=[c[1] for c in ci]
    return T
if __name__=='__main__':
    os.makedirs('paper/run_data',exist_ok=True)
    pd.set_option('display.width',220); pd.set_option('display.max_rows',500)
    s4['arm']=s4.arm
    late=lambda d:d[d.layout_seed.between(6500,6999)]; split=lambda d:d[d.layout_seed.between(6000,6149)|d.layout_seed.between(6500,6999)]; part=lambda d:d[d.layout_seed.between(6000,6149)]
    A=lambda d,a:d[d.arm==a]
    print('MAIN'); print(tab(pd.concat([late(s4),late(s5)]).query("arm in ['frozen','online','frozen_v2','online_v2']"),['family','arm']).round(1).to_string())
    print('LAYER'); print(tab(split(pd.concat([s4,s5])).query("arm in ['frozen','frozen_v2','dwa','dwa_v2']"),['family','arm']).round(1).to_string())
    print('PARTS'); print(tab(part(pd.concat([s4,s5])).query("arm in ['frozen','frozen_v1','frozen_ring','frozen_slip','frozen_v2']"),['family','arm']).round(1).to_string())
    T=[cmp('H9',split(A(s5,'frozen_v2')),split(A(s4,'frozen'))),cmp('H10',late(A(s5,'online_v2')),late(A(s5,'frozen_v2')),1),cmp('H11',A(r5,'online_v2'),A(r5,'frozen'),1),
       cmp('H12',part(A(s5,'frozen_ring')),part(A(s5,'frozen_v1'))),cmp('H13',part(A(s5,'frozen_slip')),part(A(s5,'frozen_v1')))]
    print('fz cols',fz.columns.tolist(),fz.arm.unique(),lr.columns.tolist(),lr.arm.unique(),inf.columns.tolist(),inf.cond.unique())
    base=fz[fz.layout_seed.between(8500,8699)&fz.set.eq('base')]
    print('SIMPLE');print(tab(base,['family','arm']).round(1).to_string())
    a=sorted(base.arm.unique());print(a)
    pl=A(base,'nominal_planner');no=A(base,'nominal_none')
    n30=base[(base.layer=='stopturn')&(base.angle==30)];n60=base[(base.layer=='stopturn')&(base.angle==60)]
    T+=[cmp('H15',pl,n30,1),cmp('H15b',pl,n60,1),cmp('H9r',pl,no)]
    CD=['corridor','deadend']
    fr=fz[(fz.cond=='nominal')&(fz.layer=='planner')&fz.layout_seed.between(8500,8999)&fz.set.isin(['base','rest'])&fz.family.isin(CD)]
    lt=lr[lr.layout_seed.between(8500,8999)]
    LP,LN=A(lt,'learn_penalty'),A(lt,'learn_nopenalty')
    print('PEN');print(tab(fr,['family']).round(1),tab(lt,['family','arm']).round(1))
    T+=[cmp('H14',LN,LP,1,CD),cmp('H10r',LP,fr,1,CD),cmp('H10n',LN,fr,1,CD)]
    # changed robots
    sens=pd.concat([fz[fz.set=='sens'],base[base.layout_seed<8550]]); rows=[]
    m=lambda d,o:d.outcome.eq(o).groupby([d.family,d.seed]).mean().groupby('seed').mean()*100
    for c in ['nominal','small','large','noisy','delay100','delay200','heavy','weak']:
        x,y=sens[(sens.cond==c)&(sens.layer=='planner')],sens[(sens.cond==c)&(sens.layer=='none')]
        for o in('success','collision'):
            d=(m(x,o)-m(y,o)).values;p,r,n=exact_wilcoxon(d);rows.append([c,o,m(y,o).mean(),m(x,o).mean(),d.mean(),r,p,m(y,o).std(),m(x,o).std()])
    R=pd.DataFrame(rows,columns='cond out none layer diff r p sd_none sd_layer'.split());k=R.cond!='nominal';R.loc[k,'holm']=holm(R[k].p);print('ROBOTS');print(R.round(4).to_string())
    rows=[]
    for c in['delay100','delay200','weak']:
        z=inf[inf.cond==c];x,y=sens[(sens.cond==c)&(sens.layer=='planner')],sens[(sens.cond==c)&(sens.layer=='none')]
        for o in('success','collision'):
            for nm,q in(('vs layer',x),('vs none',y)):
                d=(m(z,o)-m(q,o)).values;p,r,n=exact_wilcoxon(d);rows.append([c,o,nm,m(z,o).mean(),d.mean(),r,p])
    I=pd.DataFrame(rows,columns='cond out vs inf diff r p'.split());I['holm']=holm(I.p);print('INFORMED');print(I.round(4).to_string())
    X=pd.concat(T);X.drop(columns='d').to_csv('paper/run_data/check_tests.csv',index=False)
    print(X.drop(columns='d').round(4).to_string())
    R.to_csv('paper/run_data/check_robots.csv');I.to_csv('paper/run_data/check_informed.csv')
