"""Generate E0 figures from physical data, never substitute a predicted landing."""
import csv
from pathlib import Path

import numpy as np


def plot_campaign(out,metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out)
    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for i,m in enumerate(metrics):
        angle=m['angle_deg']; r=m['release']; l=m['landing']; b=m['ballistic']
        label=f'{angle:g}°' + ('' if m['valid'] else ' (invalid)')
        color=f'C{i}'
        marker='o' if m['valid'] else 'x'
        if l is not None:
            axes[0,0].scatter(angle,l['distance_past_rim_m'],marker=marker,color=color)
        if b is not None:
            axes[0,0].scatter(angle,b['distance_past_rim_m'],marker='D',facecolors='none',edgecolors=color)
        if r is not None:
            axes[0,1].scatter(angle,r['speed_m_s'],marker=marker,color=color)
            axes[1,0].scatter(angle,r['elevation_deg'],marker=marker,color=color)
        if m['motion_window_complete']:
            axes[1,1].scatter(angle,m['effort_arm_s'],marker=marker,color=color)
        axes[0,0].plot([],[],color=color,marker=marker,linestyle='none',label=label)
    angles=[m['angle_deg'] for m in metrics]
    axes[0,0].plot([],[],color='black',marker='D',markerfacecolor='none',linestyle='none',label='Ballistic prediction')
    axes[0,0].axhline(0,color='0.5',lw=.8)
    axes[0,1].axhline(metrics[0]['nominal_release_speed_m_s'],color='0.5',ls='--',label='Nominal')
    axes[1,0].plot([min(angles),max(angles)],[min(angles),max(angles)],'--',color='0.5',label='Nominal')
    for ax,y in zip(axes.flat,['Distance past rim (m)','Release speed (m/s)','Measured elevation (deg)','Arm torque effort (s)']):
        ax.set(xlabel='Prescribed delivery angle (deg)',ylabel=y,xticks=angles)
        ax.grid(alpha=.2)
    for ax in (axes[0,0],axes[0,1],axes[1,0]): ax.legend(fontsize=8)
    fig.savefig(out/'e0_results.pdf');fig.savefig(out/'e0_results.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(len(metrics),1,figsize=(9,3*len(metrics)),sharex=True,squeeze=False,constrained_layout=True)
    for ax,m in zip(axs[:,0],metrics):
        folder=out/f'angle_{m["angle_deg"]:g}deg'
        with np.load(folder/'rollout.npz',allow_pickle=False) as f:
            names=f['arm_names'].tolist();caps=f['torque_caps_nm']
        with (folder/'trace.csv').open() as f:
            rows=list(csv.DictReader(f))
        if rows:
            t=np.array([float(row['time_s']) for row in rows])
            for n,cap in zip(names,caps):
                ax.plot(t,[float(row[n+':torque_nm'])/cap for row in rows],label=n.removeprefix('right_').removesuffix('_joint'))
        ax.axhline(1,color='0.5',ls='--');ax.axhline(-1,color='0.5',ls='--')
        ax.axvline(m['delivery_s'],color='0.5',ls=':',label='Nominal release')
        if m['release'] is not None: ax.axvline(m['release']['time_s'],color='black',ls='--',label='Physical release')
        ax.set(title=f'{m["angle_deg"]:g}°'+('' if m['valid'] else ' — invalid'),ylabel='Torque / URDF limit',
               xlim=(0,m['delivery_s']+m['brake_s']))
        ax.grid(alpha=.15)
    axs[0,0].legend(ncol=3,fontsize=7);axs[-1,0].set_xlabel('Time (s)')
    fig.savefig(out/'e0_torques.pdf');fig.savefig(out/'e0_torques.png',dpi=160);plt.close(fig)
