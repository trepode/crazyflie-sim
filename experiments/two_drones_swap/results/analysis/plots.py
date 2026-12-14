from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from load_data import drone_speeds


def save(fig, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=300,bbox_inches='tight',facecolor='white'); plt.close(fig)


def series(g, cols, dt):
    g=g.sort_values('time').copy()
    g.loc[~g.phase.eq('orca') | (g.time.diff()>2.5*dt),cols]=np.nan
    return g


def style(ax, title, xlabel, ylabel):
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.22)
    if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8,loc='best')


def local_plots(df,runs,example,reason,folder):
    meta,nav,starts,goals=runs[example.run_id]; p=meta['parameters']; dt=p['DT']; speeds=drone_speeds(meta)
    label=f'{example.run_label} — {reason}'
    def xy(ax):
        for i,g in nav.groupby('rb_id'):
            g=series(g,['motive_x','motive_y'],dt)
            line,=ax.plot(g.motive_x,g.motive_y,label=f'Drone {i}')
            c=line.get_color(); ax.scatter(*starts[i],marker='o',facecolors='none',edgecolors=c); ax.scatter(*goals[i],marker='x',color=c)
            ax.add_patch(plt.Circle(goals[i],p['GOAL_RADIUS'],fill=False,ls=':',color=c))
        ax.set_aspect('equal',adjustable='datalim'); style(ax,f'XY trajectories — {example.run_label}','X [m]','Y [m]')
    def sep(ax):
        radii=set(); stops=set()
        for r in df.itertuples():
            m,n,*_=runs[r.run_id]; q=m['parameters']; radii.add(2*q['RADIUS']); stops.add(q['MIN_SEPARATION'])
            g=n.groupby('time').agg(separation=('separation','min'),phase=('phase','first')).reset_index(); g=series(g,['separation'],q['DT'])
            ax.plot(g.time,g.separation,lw=2 if r.run_id==example.run_id else 1.2,label=f'{r.run_label} ({r.status})')
        for v in sorted(radii): ax.axhline(v,ls='--',color='black',lw=1,label=f'2R = {v:g} m')
        for v in sorted(stops): ax.axhline(v,ls=':',color='gray',lw=1,label=f'Stop = {v:g} m')
        style(ax,'Inter-drone distance — all runs','Time [s]','Separation [m]')
    def goal(ax):
        for i,g in nav.groupby('rb_id'):
            g=series(g,['goal_error'],dt); ax.plot(g.time,g.goal_error,label=f'Drone {i}')
        ax.axhline(p['GOAL_RADIUS'],ls='--',color='gray',label='Goal radius'); style(ax,f'Distance to goal — {example.run_label}','Time [s]','Goal error [m]')
    def correction(ax):
        for i,g in nav.groupby('rb_id'):
            g=series(g,['correction'],dt); ax.plot(g.time,100*g.correction/speeds[i],label=f'Drone {i}')
        style(ax,f'ORCA intervention — {example.run_label}','Time [s]','Correction / preferred speed [%]')
    def tracking(ax):
        for k,(i,g) in enumerate(nav.groupby('rb_id')):
            cols=[f'{s}_v{d}' for s in ('motive','orca') for d in ('x','y')]; g=series(g,[c for c in cols if c in g],dt)
            for s,l,ls in [('orca','ORCA output','--'),('motive','measured','-')]:
                if {s+'_vx',s+'_vy'}<=set(g): ax.plot(g.time,np.hypot(g[s+'_vx'],g[s+'_vy']),color=f'C{k}',ls=ls,label=f'Drone {i}: {l}')
        style(ax,f'Speed tracking — {example.run_label}','Time [s]','Speed [m/s]')
    plots=[('01_xy_trajectories',xy),('02_all_runs_separation',sep),('03_goal_error',goal),('04_orca_intervention',correction),('05_velocity_tracking',tracking)]
    for name,draw in plots:
        fig,ax=plt.subplots(figsize=(7.4,4.7),layout='constrained'); draw(ax)
        if draw is not sep: fig.suptitle(label,fontsize=9)
        save(fig,folder/'single'/f'{name}.png')
    # Same five panels, divided into navigation and controller figures.
    fig,axs=plt.subplots(1,3,figsize=(17,5),layout='constrained')
    for ax,draw in zip(axs,[xy,sep,goal]): draw(ax)
    fig.suptitle(label,fontsize=11); save(fig,folder/'grouped'/'01_navigation.png')
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,draw in zip(axs,[correction,tracking]): draw(ax)
    fig.suptitle(label,fontsize=11); save(fig,folder/'grouped'/'02_control.png')


def tradeoff(groups,output):
    fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
    for j,(name,df,total) in enumerate(groups):
        if df.empty: continue
        s=df[df.success].dropna(subset=['normalized_time','min_distance'])
        if s.empty: print(f'WARNING {name}: no successful runs for trade-off'); continue
        c=f'C{j%10}'; ax.scatter(s.normalized_time,s.min_distance,color=c,alpha=.45,s=35)
        ax.scatter(s.normalized_time.mean(),s.min_distance.mean(),color=c,s=105,edgecolors='black',label=f'{name} ({len(s)}/{total})')
    style(ax,'Safety–efficiency trade-off — successful runs','Normalized completion time','Minimum separation [m]')
    if not ax.get_legend_handles_labels()[0]: ax.text(.5,.5,'No usable successful runs',transform=ax.transAxes,ha='center')
    save(fig,output)
