"""Post-processing for the four-drone Gazebo swap experiment."""
import csv
import json
import math
from itertools import combinations
from statistics import mean


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_results(output, rows, status, args, dt, horizon, height):
    (output / 'status.txt').write_text(status + '\n')
    config = {**vars(args), 'dt': dt, 'time_horizon': horizon,
              'flight_height': height, 'velocity_source': 'stateEstimate'}
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    write_csv(output / 'gazebo_orca_4_swap.csv', rows)
    summary = {'status': status, 'success': status == 'GOALS_REACHED',
               'samples': len(rows), 'observed_duration_s': None}
    events = []
    if rows:
        t = [r['t'] for r in rows]
        summary.update(observed_duration_s=t[-1],
                       minimum_separation_m=min(r['min_distance'] for r in rows),
                       samples_below_orca_radius=sum(r['min_distance'] < 2*args.radius for r in rows),
                       pair_minimum_m={f'{i}{j}': min(r[f'distance_{i}{j}'] for r in rows)
                                       for i,j in combinations(range(1,5),2)})
        summary['drones'] = {}
        for k in range(1,5):
            path = sum(math.hypot(b[f'x{k}']-a[f'x{k}'], b[f'y{k}']-a[f'y{k}'])
                       for a,b in zip(rows, rows[1:]))
            straight = math.hypot(rows[0][f'x{k}']-rows[0][f'goal_x{k}'], rows[0][f'y{k}']-rows[0][f'goal_y{k}'])
            corrections = [r[f'orca_correction{k}'] for r in rows if f'orca_correction{k}' in r]
            summary['drones'][f'CF{k}'] = {
                'path_length_xy_m': path, 'straight_distance_m': straight,
                'final_goal_error_m': rows[-1][f'goal_distance{k}'],
                'mean_sample_speed_m_s': mean(r[f'measured_speed{k}'] for r in rows),
                'max_speed_m_s': max(r[f'measured_speed{k}'] for r in rows),
                'mean_orca_correction_m_s': mean(corrections) if corrections else None,
                'first_arrival_s': next((r['t'] for r in rows if r.get(f'arrived{k}')), None)}
        summary['bias'] = {}
        for pair in ('12','34'):
            active = False
            for r in rows:
                current = bool(r[f'bias_pair{pair}'])
                if current != active:
                    events.append({'t':r['t'],'pair':pair,'event':'RIGHT_BIAS_ON' if current else 'RIGHT_BIAS_OFF'})
                active = current
            summary['bias'][pair] = {'activations': rows[-1][f'bias_activations{pair}'],
                'observed_active_s': sum(b['t']-a['t'] for a,b in zip(rows,rows[1:]) if a[f'bias_pair{pair}'])}
        times = [r['orca_compute_ms'] for r in rows if 'orca_compute_ms' in r]
        loops = [r['loop_compute_ms'] for r in rows if 'loop_compute_ms' in r]
        summary['timing'] = {'mean_orca_ms': mean(times) if times else None,
                             'max_orca_ms': max(times) if times else None,
                             'loop_overruns': sum(v > 1000*dt for v in loops)}
    events.append({'t': rows[-1]['t'] if rows else None, 'pair':'', 'event':status})
    write_csv(output / 'events.csv', sorted(events, key=lambda e: e['t'] or 0))
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print('Results:', output.resolve())
    if rows:
        try:
            plot_results(output, rows, args, height)
        except Exception as exc:
            (output / 'plot_error.txt').write_text(str(exc))
            print('Plot generation failed:', exc)


def plot_results(output, rows, args, height):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = output / 'plots'
    folder.mkdir(exist_ok=True)
    t = [r['t'] for r in rows]
    def values(key):
        return [r.get(key, math.nan) for r in rows]
    def finish(fig, name):
        fig.tight_layout()
        for ext in ('png','svg'):
            fig.savefig(folder / f'{name}.{ext}', dpi=220, bbox_inches='tight')
        plt.close(fig)
    def setup(title, ylabel):
        fig, ax = plt.subplots(figsize=(9,4.5))
        ax.set(title=title, xlabel='Time [s]', ylabel=ylabel)
        ax.grid(alpha=.22)
        return fig, ax
    fig, ax = plt.subplots(figsize=(7,7))
    for k in range(1,5):
        x,y = values(f'x{k}'),values(f'y{k}')
        line, = ax.plot(x,y,label=f'CF{k}')
        c=line.get_color()
        ax.scatter(x[0],y[0],c=c,marker='o')
        ax.scatter(rows[0][f'goal_x{k}'],rows[0][f'goal_y{k}'],edgecolors=c,facecolors='none',marker='s',s=110)
        ax.scatter(x[-1],y[-1],c=c,marker='x',s=70)
    ax.set(title='XY trajectories (circle: start, square: goal, cross: final)',xlabel='X [m]',ylabel='Y [m]',aspect='equal')
    ax.grid(alpha=.22); ax.legend(); finish(fig,'01_trajectories')
    fig,ax=setup('Pairwise horizontal separation','Distance [m]')
    for i,j in combinations(range(1,5),2):
        ax.plot(t,values(f'distance_{i}{j}'),label=f'CF{i}–CF{j}')
    ax.plot(t,values('min_distance'),color='black',linewidth=2,label='Minimum')
    ax.axhline(2*args.radius,linestyle='--',label='Combined ORCA radius')
    ax.axhline(args.emergency_distance,linestyle=':',color='red',label='Emergency threshold')
    ax.legend(ncol=3,fontsize=8); finish(fig,'02_separation')
    for name,title,key,ylabel,threshold in [
        ('03_goal_error','Distance to goal','goal_distance','Distance [m]',args.goal_tolerance),
        ('05_altitude','Altitude','z','Z [m]',height),
        ('06_orca_correction','ORCA velocity correction','orca_correction','Correction [m/s]',None),
        ('07_tracking_error','Instantaneous command–state velocity difference','tracking_error','Difference [m/s]',None)]:
        fig,ax=setup(title,ylabel)
        for k in range(1,5): ax.plot(t,values(f'{key}{k}'),label=f'CF{k}')
        if threshold is not None: ax.axhline(threshold,linestyle='--',color='gray',label='Reference')
        ax.legend(); finish(fig,name)
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
    for k,ax in enumerate(axes.flat,1):
        for key,label,style in [('pd_speed','PD','--'),('pref_speed','Preferred after bias',':'),('orca_speed','ORCA','-'),('measured_speed','Measured','-.')]:
            ax.plot(t,values(f'{key}{k}'),style,label=label)
        ax.set(title=f'CF{k}',xlabel='Time [s]',ylabel='XY speed [m/s]'); ax.grid(alpha=.22)
    axes[0,0].legend(fontsize=8); finish(fig,'04_velocities')
    fig,ax=setup('Right-bias activation','Active (0/1)')
    for pair in ('12','34'): ax.step(t,values(f'bias_pair{pair}'),where='post',label=f'Pair {pair}')
    ax.set_yticks([0,1]); ax.legend(); finish(fig,'08_deadlock_bias')
    fig,ax=setup('Control computation time','Time [ms]')
    ax.plot(t,values('orca_compute_ms'),label='ORCA (all drones)')
    ax.plot(t,values('loop_compute_ms'),label='Control cycle')
    ax.axhline(1000*0.05,linestyle='--',label='Nominal cycle budget')
    ax.legend(); finish(fig,'09_computation_time')