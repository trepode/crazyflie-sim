"""Generate four report-ready PNG figures from the EXP01–EXP06 folders."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis_core import collect, choose_example
from load_data import drone_speeds
from plots import save, series

NAMES = ['R = 0.3 m', 'R = 0.4 m', 'Yaw misalignment', 'High velocity', 'Asymmetric speed', 'Higher damping']
COLORS = ['#0072B2', '#D55E00']


def panel(ax, title, x, y):
    ax.set(title=title, xlabel=x, ylabel=y)
    ax.grid(alpha=.18)
    ax.spines[['top','right']].set_visible(False)


def example(group):
    name, df, runs, total = group
    row, reason = choose_example(df)
    print(f'{name}: {row.run_id} — {reason}')
    return runs[row.run_id], row


def yaw_angle(run):
    meta, nav, starts, goals = run
    angles = []
    for i,g in nav[nav.phase.eq('orca')].groupby('rb_id'):
        heading = np.deg2rad(g.motive_yaw_deg.iloc[0])
        d = np.asarray(goals[i])-starts[i]
        angle = np.arctan2(d[1],d[0])
        angles.append(abs(np.rad2deg(np.arctan2(np.sin(heading-angle),np.cos(heading-angle)))))
    return max(angles) if angles and np.isfinite(angles).all() else -1


def xy(ax, run, title, heading=False):
    meta, nav, starts, goals = run
    for k,i in enumerate(meta['arguments']['ids']):
        g=nav[nav.rb_id.eq(i)]; c=COLORS[k]
        q=series(g,['motive_x','motive_y'],meta['parameters']['DT'])
        ax.plot(q.motive_x,q.motive_y,color=c,label=f'Drone {k+1}')
        ax.scatter(*starts[i],facecolors='none',edgecolors=c,marker='o',zorder=4)
        ax.scatter(*goals[i],color=c,marker='x',zorder=4)
        if heading:
            h=np.deg2rad(g[g.phase.eq('orca')].motive_yaw_deg.iloc[0])
            ax.quiver(*starts[i], .18*np.cos(h), .18*np.sin(h), angles='xy', scale_units='xy', scale=1, color='red', zorder=5)
    panel(ax,title,'X [m]','Y [m]'); ax.set_aspect('equal',adjustable='box')


def sep(ax, group, title):
    _,df,runs,_=group; radii=set(); stops=set()
    for row in df.itertuples():
        m,n,*_=runs[row.run_id]; p=m['parameters']; radii.add(2*p['RADIUS']); stops.add(p['MIN_SEPARATION'])
        g=n.groupby('time').agg(separation=('separation','min'),phase=('phase','first')).reset_index()
        g=series(g,['separation'],p['DT'])
        ax.plot(g.time,g.separation,ls='-' if row.success else '--',label=row.run_label+(' (failed)' if not row.success else ''))
    for r in sorted(radii): ax.axhline(r,color='black',ls=':',label=f'2R = {r:g} m')
    for s in sorted(stops): ax.axhline(s,color='gray',ls='-.',label=f'Stop = {s:g} m')
    panel(ax,title,'Time [s]','Separation [m]'); ax.legend(ncol=2,fontsize=8)


def same_limits(axes, x=True, y=True):
    if x:
        limits=[a.get_xlim() for a in axes]; lim=(min(t[0] for t in limits),max(t[1] for t in limits))
        for a in axes:a.set_xlim(lim)
    if y:
        limits=[a.get_ylim() for a in axes]; lim=(min(t[0] for t in limits),max(t[1] for t in limits))
        for a in axes:a.set_ylim(lim)


def radius_figure(groups,out):
    fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for j in range(2):
        run,row=example(groups[j]); xy(ax[0,j],run,f'({chr(97+j)}) {NAMES[j]} — {row.run_label}')
        sep(ax[1,j],groups[j],f'({chr(99+j)}) {NAMES[j]} — all runs')
    same_limits(list(ax[0])); same_limits(list(ax[1]))
    ax[0,0].legend(handles=[Line2D([0],[0],color=c,label=f'Drone {k+1}') for k,c in enumerate(COLORS)]+[Line2D([0],[0],marker='o',color='black',markerfacecolor='none',ls='',label='Start'),Line2D([0],[0],marker='x',color='black',ls='',label='Goal')],fontsize=8)
    save(fig,out/'01_radius_comparison.png')


def yaw_figure(group,out):
    name,df,runs,_=group
    candidates=df[df.success & df.min_distance.notna()]
    if candidates.empty: candidates=df
    row=max(candidates.itertuples(),key=lambda r:yaw_angle(runs[r.run_id]))
    run=runs[row.run_id]; print(f'{name}: yaw example {row.run_id}; max initial offset {yaw_angle(run):.1f} deg; {row.status}')
    fig,ax=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    xy(ax[0],run,f'(a) Initial headings — {row.run_label}',True); ax[0].legend(fontsize=9)
    ax[0].set_xlim(right=1.2)
    ax[0].set_ylim(-1.0, 0.6)
    m,n,*_=run
    for k,i in enumerate(m['arguments']['ids']):
        g=series(n[n.rb_id.eq(i)],['orca_vx','orca_vy','motive_vx','motive_vy'],m['parameters']['DT'])
        e=np.hypot(g.orca_vx-g.motive_vx,g.orca_vy-g.motive_vy)
        ax[1].plot(g.time,e,color=COLORS[k],label=f'Drone {k+1}')
    panel(ax[1],'(b) Vector velocity tracking error','Time [s]',r'$\|v^{ORCA}-\hat{v}\|$ [m/s]'); ax[1].legend()
    save(fig,out/'02_yaw_misalignment.png')


def speed_figure(groups,out):
    fig,ax=plt.subplots(3,2,figsize=(10,8.4),layout='constrained')
    for j,group in enumerate(groups):
        run,row=example(group); m,n,*_=run; p=m['parameters']; speeds=drone_speeds(m)
        for k,i in enumerate(m['arguments']['ids']):
            g=series(n[n.rb_id.eq(i)],['goal_error','correction'],p['DT'])
            ax[j,0].plot(g.time,g.goal_error,color=COLORS[k],label=f'Drone {k+1}')
            ax[j,1].plot(g.time,100*g.correction/speeds[i],color=COLORS[k])
        ax[j,0].axhline(p['GOAL_RADIUS'],ls=':',color='gray',label='Goal tolerance')
        panel(ax[j,0],f'({chr(97+2*j)}) {NAMES[j+3]} — {row.run_label}','Time [s]','Goal error [m]')
        panel(ax[j,1],f'({chr(98+2*j)}) {NAMES[j+3]} — {row.run_label}','Time [s]','ORCA correction [%]')
    for j in range(2): same_limits(list(ax[:,j]))
    ax[0,0].legend(fontsize=8); save(fig,out/'03_speed_damping_comparison.png')


def global_figure(groups,out):
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
    for j,group in enumerate(groups):
        _,df,_,total=group; s=df[df.success].dropna(subset=['normalized_time','min_distance'])
        if s.empty: continue
        c=f'C{j}'; ax.scatter(s.normalized_time,s.min_distance,color=c,alpha=.45,s=36)
        ax.scatter(s.normalized_time.mean(),s.min_distance.mean(),color=c,s=115,edgecolor='black',label=f'EXP{j+1:02d}: {NAMES[j]} ({len(s)}/{total})')
    panel(ax,'','Normalized completion time','Minimum separation [m]')
    ax.legend(loc='center left',bbox_to_anchor=(1.01,.5),fontsize=9,frameon=False)
    save(fig,out/'04_safety_efficiency_tradeoff.png')


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('data',type=Path); ap.add_argument('--out',type=Path,default=Path('report_figures')); a=ap.parse_args()
    plt.rcParams.update({'font.size':11,'axes.titlesize':11,'axes.labelsize':11,'legend.fontsize':9,'lines.linewidth':1.6})
    found=list(collect(a.data)); groups=[]
    for j in range(1,7):
        matches=[g for g in found if g[0].startswith(f'EXP{j:02d}_')]
        if len(matches)!=1 or matches[0][1].empty: raise SystemExit(f'Expected exactly one usable EXP{j:02d}_* folder')
        groups.append(matches[0])
    extra=[g[0] for g in found if g[0] not in [h[0] for h in groups]]
    if extra: print('WARNING extra folders excluded from report:',extra)
    radius_figure(groups[:2],a.out); yaw_figure(groups[2],a.out); speed_figure(groups[3:],a.out); global_figure(groups,a.out)

if __name__=='__main__': main()
