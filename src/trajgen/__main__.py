"""Run E0 from the repository root: python -m src.trajgen [--help]."""
import argparse
import csv
import json
from pathlib import Path
import sys

from ..configuration import dump_yaml, load_yaml, repo_path
from .experiment import Experiment, validate_settings, write_json


def flatten(m):
    r,l,b = m['release'] or {},m['landing'] or {},m['ballistic'] or {}
    return dict(prescribed_angle_deg=m['angle_deg'],valid=m['valid'],invalid_reasons='; '.join(m['invalid_reasons']),
                stroke_m=m['stroke_m'],delivery_s=m['delivery_s'],brake_s=m['brake_s'],
                nominal_speed_m_s=m['nominal_release_speed_m_s'],release_reason=m['release_reason'],
                release_elevation_deg=r.get('elevation_deg'),release_speed_m_s=r.get('speed_m_s'),
                release_height_m=r.get('height_m'),release_azimuth_deg=r.get('azimuth_deg'),
                release_timing_error_s=r.get('timing_error_s'),distance_past_rim_m=l.get('distance_past_rim_m'),
                flight_range_m=l.get('horizontal_range_m'),ballistic_distance_past_rim_m=b.get('distance_past_rim_m'),
                ballistic_flight_range_m=b.get('horizontal_range_m'),inside_sector=l.get('inside_sector'),
                beyond_rim=l.get('beyond_rim'),effort_arm_s=m['effort_arm_s'],
                effort_to_release_arm_s=m['effort_to_release_arm_s'],motion_window_complete=m['motion_window_complete'],
                peak_normalized_torque=m['peak_normalized_torque'],actual_max_speed_ratio=m['actual_max_speed_ratio'],
                max_tracking_error_rad=max(m['max_tracking_error_rad'].values()),
                fixture_max_translation_m=m['fixture_max_translation_m'],fixture_max_rotation_deg=m['fixture_max_rotation_deg'],
                fixture_max_joint_rad=m['fixture_max_joint_rad'])


def collect(out,metrics):
    rows = [flatten(m) for m in metrics]
    with (out/'e0.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_json(out/'summary.json',metrics)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=repo_path('configs/trajgen/arm_only.yaml'))
    parser.add_argument('--base-config',type=Path,help='Optional existing trajopt YAML (model/keyframe/playback settings)')
    parser.add_argument('--start-run',type=Path,help='Optional matching 4 kg solved run: initial qpos and cradle only')
    parser.add_argument('--out',type=Path,help='Fresh output directory; default from E0 config')
    parser.add_argument('--angles',nargs=3,type=float,metavar=('A','B','C'),help='Override the three prescribed angles')
    parser.add_argument('--delivery-s',type=float,help='One common delivery duration')
    parser.add_argument('--stroke-m',type=float,help='Use exactly this common stroke, no shorter fallback')
    parser.add_argument('--preflight-only',action='store_true',help='Settle and check the three paths, without executing throws')
    parser.add_argument('--pictures',action='store_true',help='Render filmstrip and GIF using existing playback renderer')
    args=parser.parse_args(argv)
    cfg=load_yaml(args.config)
    if args.angles is not None: cfg['angles_deg']=args.angles
    if args.delivery_s is not None: cfg['delivery_s']=args.delivery_s
    if args.stroke_m is not None: cfg['stroke_candidates_m']=[args.stroke_m]
    validate_settings(cfg)
    out=(args.out or repo_path(cfg['output_dir'])).resolve()
    if out.exists() and any(out.iterdir()):
        parser.error(f'Output directory already contains data: {out}; use a new --out')
    out.mkdir(parents=True,exist_ok=True)
    dump_yaml(cfg,out/'e0_config.yaml')
    status=dict(state='initializing',start_run=None if args.start_run is None else str(args.start_run.resolve()))
    write_json(out/'status.json',status)
    try:
        exp=Experiment(cfg,args.base_config,args.start_run)
        dump_yaml(exp.base,out/'base_config.yaml')
        import numpy as np
        np.savez_compressed(out/'initial_state.npz',qpos=exp.snapshot.qpos,qvel=exp.snapshot.qvel,
                            ctrl=exp.snapshot.ctrl,center_in_wrist_m=exp.center,fixture_reference_qpos=exp.fixture,
                            fixture_eq_data=exp.model.eq_data)
        print(f'Common fixed-base grasp settled ({exp.source}).',flush=True)
        length,paths=exp.preflight(out)
        print(f'Common feasible stroke: {length:.3f} m; angles: {cfg["angles_deg"]}',flush=True)
        for a,path in paths.items():
            t=np.linspace(0,path.end,int(np.ceil(path.end/exp.dt))+1)
            refs=[path.reference(x) for x in t]
            folder=out/f'angle_{a:g}deg';folder.mkdir()
            np.savez_compressed(folder/'reference.npz',t=t,q=np.array([x[0] for x in refs]),
                                dq=np.array([x[1] for x in refs]),ddq=np.array([x[2] for x in refs]),
                                cart_acc=np.array([x[3] for x in refs]),center_in_wrist_m=exp.center,
                                start_point_m=path.p0,direction=path.direction,arm_names=[exp.names[i] for i in exp.arm])
        if args.preflight_only:
            write_json(out/'status.json',dict(state='preflight_complete',stroke_m=length))
            return 0
        metrics=[]
        for a,path in paths.items():
            folder=out/f'angle_{a:g}deg'
            print(f'Executing {a:g}° ...',flush=True)
            m=exp.run(a,path,folder);metrics.append(m);collect(out,metrics)
            print(json.dumps(flatten(m),indent=2),flush=True)
            if args.pictures:
                try:
                    exp.pictures(path,folder,m)
                except Exception as exc:
                    write_json(folder/'render_error.json',dict(error=f'{type(exc).__name__}: {exc}'))
                    print(f'Rendering failed for {a:g}°: {exc}',file=sys.stderr)
        from .plots import plot_campaign
        plot_campaign(out,metrics)
        valid=sum(m['valid'] for m in metrics)
        write_json(out/'status.json',dict(state='complete',valid=valid,settings=len(metrics),stroke_m=length))
        print(f'E0 complete: {valid}/{len(metrics)} valid physical releases; results: {out}',flush=True)
        return 0 if valid==len(metrics) else 2
    except Exception as exc:
        write_json(out/'status.json',{**status,'state':'failed','error':f'{type(exc).__name__}: {exc}'})
        raise


if __name__=='__main__':
    raise SystemExit(main())
