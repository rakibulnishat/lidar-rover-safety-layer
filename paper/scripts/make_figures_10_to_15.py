"""Figures 10 to 15 of the paper, drawn from paper/run_data/ (python paper/scripts/build_run_data.py). Every file is saved through
the no-overlap check in figcheck.py. Run from the top folder: python paper/scripts/make_figures_10_to_15.py"""
import pandas as pd, numpy as np
import os
HERE=os.path.dirname(os.path.abspath(__file__)); D='paper/run_data/'
ENV=["Clutter","Corridor","Dead end","Moving obstacles","Slippery floor","Low obstacles"]
L=lambda n:pd.read_csv(D+n+'.csv',low_memory=False)
def rate(d,by): return d.assign(reached=d.outcome.eq('reached')*100.,crashed=d.outcome.eq('crashed')*100.).groupby(by)[['reached','crashed']].mean()
m=L('06_main_deployment'); p=m[m.layout<6150]
PC=['frozen','frozen + LiDAR-only layer','frozen + LiDAR-only layer + low ring','frozen + LiDAR-only layer + slip detector','frozen + safety layer']
parts=rate(p[p.condition.isin(PC)],['condition','environment'])
s=L('09_simple_rule_and_changed_robots')
r=s[(s.robot=='unchanged robot')&(s.layout<8700)]; RC=['frozen, no layer','frozen, stop-and-turn, narrow','frozen, stop-and-turn, wide','frozen, safety layer']
rule=rate(r,['environment','condition'])
c=pd.concat([s[(s.layout<8550)&s.condition.isin([RC[0],RC[3]])],L('10_informed_planner_exploratory')])
rob=rate(c,['robot','condition','policy','environment']).groupby(['robot','condition','policy']).mean()
t=L('12_stopping_condition'); t=t[t.analysed]; st=rate(t,['robot','condition','policy','environment']).groupby(['robot','condition','policy']).mean()
q=L('11_takeover_penalty'); q=q[q.layout>=8500]; f=s[(s.robot=='unchanged robot')&(s.condition==RC[3])&(s.layout>=8500)&s.environment.isin(['Corridor','Dead end'])].assign(condition='frozen + safety layer')
pen=rate(pd.concat([q,f]),['environment','condition','policy'])
w=pen.reached.unstack(1)
import os, sys, re
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
sys.path.insert(0,HERE); from figcheck import save_checked
O='paper/figures/'; os.makedirs(O,exist_ok=True)
plt.rcParams.update({'figure.dpi':200,'text.hinting':'no_hinting','font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'axes.axisbelow':True,'xtick.major.width':.6,'ytick.major.width':.6,'hatch.linewidth':.5,'savefig.bbox':None})
BK,BL,GR,VE,PU='#000000','#0072B2','#009E73','#D55E00','#CC79A7'; GREY='#6B6B6B'

# ---------------- Figure 10: heatmaps
Mr=parts.reached.unstack(0)[PC].loc[ENV]; Mc=parts.crashed.unstack(0)[PC].loc[ENV]
tp={e:[(Mr.loc[e].iloc[j],Mc.loc[e].iloc[j]) for j in range(5)] for e in ENV}
VN=['No\nlayer','LiDAR\nonly','+ low\nring','+ slip\ndetector','+ both']

from matplotlib.colors import to_rgb
lum=lambda c:np.dot([.2126,.7152,.0722],[x/12.92 if x<=.03928 else ((x+.055)/1.055)**2.4 for x in to_rgb(c[:3])])
fig,axs=plt.subplots(1,2,figsize=(6.5,3.05),layout='constrained')
for k,(ax,cm,tt) in enumerate(zip(axs,['Blues','Oranges'],['Goals reached (%)','Crashed (%)'])):
    A=np.array([[float(tp[e][j][k]) for j in range(5)] for e in ENV]); im=ax.pcolormesh(np.arange(6),np.arange(7),A,cmap=cm,vmin=0,vmax=100,edgecolors='white',linewidth=1.5)
    ax.set_ylim(6,0); ax.set_xticks(np.arange(5)+.5,VN); ax.set_yticks(np.arange(6)+.5,ENV if k==0 else ['']*6); ax.tick_params(length=0)
    for sp in ax.spines.values(): sp.set_visible(False)
    for i in range(6):
        for j in range(5):
            l_=lum(matplotlib.colormaps[cm](A[i,j]/100)); ax.text(j+.5,i+.5,f'{A[i,j]:.1f}',ha='center',va='center',fontsize=7,color='white' if 1.05/(l_+.05)>(l_+.05)/.05 else 'black')
    cb=fig.colorbar(im,ax=ax,location='top',shrink=.9,aspect=32,pad=.03); cb.set_label(tt); cb.outline.set_visible(False); cb.ax.tick_params(length=2)
# Shows: fig10_layer_parts.png: Parts of the safety layer: two heatmaps, six environments down, five layer versions across, share of goals reached and share crashed. With low obstacles, goals rise from 46.8% with the LiDAR only to 87.3% with the low ring.
# Methods: fig10_layer_parts.png
# 1. Took the runs of ten frozen policies on the first 150 deployment layouts of each environment.
# 2. Grouped them by environment and by version of the safety layer.
# 3. Computed the share of runs that reached the goal and the share that crashed, pooled over policies.
# 4. Coloured both maps on the same 0 to 100% range and printed each value.
save_checked(fig,O+'fig10_layer_parts.png',width_px=3900,dpi=600); plt.close(fig)

# ---------------- Figure 11: trade-off map
SR=[('No layer','frozen, no layer','o',BK,1,34),('Stop-and-turn, narrow','frozen, stop-and-turn, narrow','^',PU,0,70),('Stop-and-turn, wide','frozen, stop-and-turn, wide','s',GR,0,62),('Planner layer','frozen, safety layer','D',BL,1,30)]
fig,axs=plt.subplots(2,3,figsize=(6.5,4.5),layout='constrained',sharex=True,sharey=True)
for ax,e in zip(axs.flat,ENV):
    ax.plot([0,100],[100,0],color='#999999',lw=.8,ls='--',zorder=1); ax.grid(True,color='#E3E3E3',lw=.5)
    for lab,c_,mk,co,fl,sz in SR:
        v=rule.loc[(e,c_)]; ax.scatter(v.crashed,v.reached,marker=mk,s=sz,facecolors=co if fl else 'none',edgecolors=co,linewidths=1.3,zorder=3)
    ax.set_xlim(-5,103); ax.set_ylim(-5,103); ax.set_xticks([0,25,50,75,100]); ax.set_yticks([0,25,50,75,100]); ax.set_title(e,fontsize=8,loc='left')
axs[1,2].text(98,88,'on the dashed line:\nno run timed out',fontsize=7,color=GREY,ha='right',va='center')
fig.supxlabel('Crashed (%)',fontsize=8); fig.supylabel('Goals reached (%)',fontsize=8)
fig.legend(handles=[Line2D([],[],ls='',marker=mk,ms=np.sqrt(sz)*.85,mfc=co if fl else 'none',mec=co,mew=1.3,label=lab) for lab,_,mk,co,fl,sz in SR],loc='outside upper center',ncol=4,frameon=False)
# Shows: fig11_simple_rule.png: Planner against a simple rule: six scatter panels, crashes across, goals reached up, four controllers. In the corridor the narrow rule crashes in 65.7% of runs and the planner layer in 1.8%.
# Methods: fig11_simple_rule.png
# 1. Took the runs of ten frozen policies on 200 new layouts of each environment.
# 2. Grouped them by controller: no layer, the stop-and-turn rule with a narrow or a wide view, and the planner layer.
# 3. Computed the share of runs that crashed and that reached the goal, pooled over policies, and drew one point for each controller.
# 4. Added the line where both shares sum to 100%; the distance below it is the share that ran out of time.
save_checked(fig,O+'fig11_simple_rule.png',width_px=3900,dpi=600); plt.close(fig)

# ---------------- Figure 12: arrows
RO=[('Unchanged','unchanged robot'),('20% smaller','20% smaller'),('20% larger','20% larger'),('3× sensor noise','3x range noise, 5% dropped beams'),('2× chassis weight','twice the chassis mass'),('0.1 s delay','commands 0.1 s late'),('0.2 s delay','commands 0.2 s late'),('Half braking','half acceleration and braking')]
G=rob.groupby(['robot','condition']).agg(['mean','std'])
for o,fn,xl in [('reached','fig12a_changed_robot_success.png','Goals reached (%, mean and SD)'),('crashed','fig12b_changed_robot_crashes.png','Crashed (%, mean and SD)')]:
    fig,ax=plt.subplots(figsize=(3.25,3.5),layout='constrained')
    for i,(lab,rn) in enumerate(RO):
        a,b=[G.loc[(rn,RC[k]),o] for k in (0,3)]; near=abs(a['mean']-b['mean'])<=a['std']+b['std']+1
        ax.plot([a['mean'],b['mean']],[i,i],color='#A9CFE6',lw=3.2,solid_capstyle='butt',zorder=2)
        ax.plot([a['mean']-a['std'],a['mean']+a['std']],[i+.25]*2,color=BK,lw=.9,solid_capstyle='butt'); ax.plot([b['mean']-b['std'],b['mean']+b['std']],[i+(.36 if near else .25)]*2,color=BL,lw=.9,solid_capstyle='butt')
        ax.scatter(a['mean'],i,s=44,facecolor='white',edgecolor=BK,linewidth=1.2,zorder=3); ax.scatter(b['mean'],i,s=17,marker='D',color=BL,zorder=4)
        k=(rn,'frozen, safety layer, informed planner')
        if k in G.index:
            q_=G.loc[k,o]; ax.plot([q_['mean']-q_['std'],q_['mean']+q_['std']],[i-.3]*2,color=VE,lw=.9); ax.scatter(q_['mean'],i-.3,marker='^',s=24,color=VE,zorder=5)
    ax.axhline(.6,color='#999999',lw=.6,ls='--'); ax.set_yticks(range(8),[r_[0] for r_ in RO]); ax.set_ylim(7.6,-.55); ax.set_xlim(0,80); ax.xaxis.grid(True,color='#DDDDDD',lw=.5); ax.tick_params(axis='y',length=0); ax.set_xlabel(xl)
    fig.legend(handles=[Line2D([],[],ls='',marker='o',mfc='white',mec=BK,mew=1.2,ms=6,label='Policy alone'),Line2D([],[],ls='',marker='D',ms=4,color=BL,label='With the layer'),Line2D([],[],ls='',marker='^',ms=5,color=VE,label='Informed layer')],loc='outside upper center',ncol=3,frameon=False,columnspacing=1.2,handletextpad=.2)
    # Shows: fig12a_changed_robot_success.png: Layer on changed robots, goals reached: linked markers for eight robots, policy alone and with the layer. On the unchanged robot goals rise from 42.9% to 65.4%; with a 0.2 s delay they fall from 40.0% to 33.3%.
    # Methods: fig12a_changed_robot_success.png
    # 1. Took the runs of ten frozen policies on 50 layouts in each of six environments, for eight robots.
    # 2. Computed each policy's share of goals reached in each environment and averaged it over the six.
    # 3. Linked the mean of the policy alone to the mean with the safety layer.
    # 4. Added triangles for the layer whose planner knows the delay or the braking; thin lines are the standard deviation over ten policies.
    # Shows: fig12b_changed_robot_crashes.png: Layer on changed robots, crashes: linked markers for eight robots, policy alone and with the layer. On the unchanged robot crashes fall from 56.2% to 13.9%; with a 0.2 s delay they rise from 59.7% to 63.4%.
    # Methods: fig12b_changed_robot_crashes.png
    # 1. Took the runs of ten frozen policies on 50 layouts in each of six environments, for eight robots.
    # 2. Computed each policy's share of crashes in each environment and averaged it over the six.
    # 3. Linked the mean of the policy alone to the mean with the safety layer.
    # 4. Added triangles for the layer whose planner knows the delay or the braking; thin lines are the standard deviation over ten policies.
    save_checked(fig,O+fn,width_px=1950,dpi=600); plt.close(fig)

# ---------------- Figure 13: upright bars
Q=st.groupby(['robot','condition']).agg(['mean','std']); T_=[('Unchanged','unchanged robot'),('0.1 s delay','commands 0.1 s late'),('0.2 s delay','commands 0.2 s late'),('Half braking','half acceleration and braking')]
CO=[('Policy alone','frozen, no layer','#4D4D4D',''),('Safety layer','frozen, safety layer',BL,''),('Longer distance','frozen, safety layer, longer distance',GR,'////'),('Informed planner','frozen, safety layer, informed planner',VE,''),('Informed, longer distance','frozen, safety layer, informed planner and longer distance',PU,'\\\\\\\\')]
for o,fn,yl in [('reached','fig13a_stopping_success.png','Goals reached (%, mean and SD)'),('crashed','fig13b_stopping_crashes.png','Crashed (%, mean and SD)')]:
    fig,ax=plt.subplots(figsize=(3.25,2.9),layout='constrained')
    for i,(lab,rn) in enumerate(T_):
        have=[c_ for c_ in CO if (rn,c_[1]) in Q.index]; w_=.165
        for j,(l_,c_,co,ha) in enumerate(have):
            v=Q.loc[(rn,c_),o]; x=i+(j-(len(have)-1)/2)*w_
            ax.bar(x,v['mean'],w_*.92,color=co,hatch=ha,edgecolor='white',linewidth=0,yerr=v['std'],error_kw=dict(lw=.8,capsize=1.6,capthick=.8,ecolor='black'))
    ax.set_xticks(range(4),[t_[0] for t_ in T_]); ax.tick_params(axis='x',length=0); ax.set_ylim(0,80); ax.yaxis.grid(True,color='#DDDDDD',lw=.5); ax.set_ylabel(yl); ax.set_xlim(-.5,3.5)
    fig.legend(handles=[Rectangle((0,0),1,1,facecolor=co,hatch=ha,edgecolor='white',linewidth=0,label=l_) for l_,_,co,ha in CO],loc='outside upper center',ncol=2,frameon=False,handlelength=1.4,handleheight=.9,columnspacing=1.2)
    # Shows: fig13a_stopping_success.png: Correcting the layer, goals reached: grouped upright bars for four robots and five controllers. With half the braking, goals reached are 48.2% with the ordinary layer and 58.6% with both corrections.
    # Methods: fig13a_stopping_success.png
    # 1. Took the runs of ten frozen policies on 30 new layouts in each of six environments.
    # 2. Computed each policy's share of goals reached in each environment and averaged it over the six.
    # 3. Drew the mean over the ten policies as a bar and their standard deviation as a whisker.
    # 4. The two informed controllers were not run on the unchanged robot, which has nothing to correct.
    # Shows: fig13b_stopping_crashes.png: Correcting the layer, crashes: grouped upright bars for four robots and five controllers. With half the braking, crashes are 46.7% with the ordinary layer and 10.8% with both corrections.
    # Methods: fig13b_stopping_crashes.png
    # 1. Took the runs of ten frozen policies on 30 new layouts in each of six environments.
    # 2. Computed each policy's share of crashes in each environment and averaged it over the six.
    # 3. Drew the mean over the ten policies as a bar and their standard deviation as a whisker.
    # 4. The two informed controllers were not run on the unchanged robot, which has nothing to correct.
    save_checked(fig,O+fn,width_px=1950,dpi=600); plt.close(fig)

# ---------------- Figure 14: one line per policy
PN=['frozen + safety layer','learning + safety layer, with penalty','learning + safety layer, no penalty']
for e,fn in [('Corridor','fig14a_penalty_corridor.png'),('Dead end','fig14b_penalty_deadend.png')]:
    Y=w.loc[e][PN]; fig,ax=plt.subplots(figsize=(3.25,2.7),layout='constrained')
    for _,y in Y.iterrows(): ax.plot(range(3),y,color='#9A9A9A',lw=.8,marker='o',ms=2.6)
    ax.errorbar([x+.07 for x in range(3)],Y.mean(),yerr=Y.std(),color=BL,lw=1.8,marker='D',ms=5,elinewidth=1,capsize=3,zorder=4)
    ax.set_xticks(range(3),['Frozen','Learning,\nwith penalty','Learning,\nno penalty']); ax.set_xlim(-.3,2.35); ax.set_ylim(0,100); ax.set_ylabel('Goals reached (%, mean and SD)'); ax.yaxis.grid(True,color='#DDDDDD',lw=.5)
    fig.legend(handles=[Line2D([],[],color='#9A9A9A',lw=.8,marker='o',ms=2.6,label='One policy'),Line2D([],[],color=BL,lw=1.8,marker='D',ms=5,label='Mean of 10 policies')],loc='outside upper center',ncol=2,frameon=False)
    # Shows: fig14a_penalty_corridor.png: Takeover penalty, corridor: one line per policy over three conditions, goals reached up. The means are 33.7% frozen, 36.2% learning with the penalty and 33.9% without it.
    # Methods: fig14a_penalty_corridor.png
    # 1. Took layouts 501 to 1,000 of the second stream in the corridor; all policies have the safety layer.
    # 2. Computed the share of goals reached for each of the ten policies in each condition.
    # 3. Linked the three values of each policy, and drew the mean and standard deviation over policies beside them.
    # Shows: fig14b_penalty_deadend.png: Takeover penalty, dead end: one line per policy over three conditions, goals reached up. The means are 72.9% frozen, 81.9% learning with the penalty and 77.9% without it.
    # Methods: fig14b_penalty_deadend.png
    # 1. Took layouts 501 to 1,000 of the second stream in the dead end; all policies have the safety layer.
    # 2. Computed the share of goals reached for each of the ten policies in each condition.
    # 3. Linked the three values of each policy, and drew the mean and standard deviation over policies beside them.
    save_checked(fig,O+fn,width_px=1950,dpi=600); plt.close(fig)

# ---------------- Figure 15: position error
x=L('18_position_error'); x['timed']=x.outcome.eq('timed out')*100.; x['reached']=x.outcome.eq('reached')*100.; x['crashed']=x.outcome.eq('crashed')*100.
q=x.groupby(['position_error','condition','policy','environment'])[['reached','crashed','timed']].mean().groupby(['position_error','condition','policy']).mean().groupby(['position_error','condition']).agg(['mean','std'])
X=np.array([0,2,5,10]); fig,axs=plt.subplots(1,3,figsize=(6.5,2.55),layout='constrained',sharey=True)
for ax,o,t_ in zip(axs,('reached','crashed','timed'),('Goals reached','Crashed','Ran out of time')):
    for a,co,mk,ls,dx in ((RC[0],BK,'o','--',-.12),(RC[3],BL,'D','-',.12)):
        v=q.xs(a,level='condition')[o]; ax.errorbar(X+dx,v['mean'],yerr=v['std'],color=co,marker=mk,ms=4,lw=1.3,ls=ls,elinewidth=.8,capsize=2)
    ax.set_title(t_,fontsize=8,loc='left'); ax.set_xticks(X); ax.set_xlim(-.7,10.7); ax.set_ylim(-2,82); ax.yaxis.grid(True,color='#DDDDDD',lw=.5)
axs[0].set_ylabel('Share of runs (%, mean and SD)'); fig.supxlabel('Position error (% of the distance driven)',fontsize=8)
fig.legend(handles=[Line2D([],[],color=BK,marker='o',ms=4,lw=1.3,ls='--',label='Policy alone'),Line2D([],[],color=BL,marker='D',ms=4,lw=1.3,label='With the safety layer')],loc='outside upper center',ncol=2,frameon=False,handlelength=3)
save_checked(fig,O+'fig15_position_error.png',width_px=3900,dpi=600); plt.close(fig)
