"""Bounded native timestamp audit; never changes samples, labels or datasets."""

import argparse
import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from src.research.protocol import ROOT, load_protocol, protocol_hash, sha256
from src.shared.core.io_utils import write_dataframe_atomic, write_json
from src.shared.video import get_video_properties, sample_frame_indices


def analyze(payload, properties, sampling):
    streams=payload.get('streams',[])
    if len(streams)!=1:
        raise ValueError('Expected exactly one selected video stream')
    stream=streams[0]
    tick=float(Fraction(stream['time_base']))
    fps=float(properties['fps'])
    if not np.isfinite(tick) or tick<=0 or not np.isfinite(fps) or fps<=0:
        raise ValueError('Invalid time base or decoder FPS')
    frames=payload.get('frames',[])
    if len(frames)<2 or any('best_effort_timestamp' not in f for f in frames):
        raise ValueError('Missing native presentation timestamps')
    pts=np.array([int(f['best_effort_timestamp'])*tick for f in frames],float)
    if not np.isfinite(pts).all() or (np.diff(pts)<=0).any():
        raise ValueError('Native timestamps must be finite and strictly increasing')
    relative=pts-pts[0]
    window=float(sampling['sampling_window_s'])
    # Two ticks accommodate timestamp quantization, capped at 5% of one native
    # frame to avoid approving dropped frames when the time base is coarse.
    tolerance=max(2e-6,min(2*tick,.05/fps))
    indices=sample_frame_indices(int(properties['frame_count']),sampling['max_frames'],fps,
                                 sampling['sample_fps'],window)
    if len(relative)<=int(indices[-1]):
        raise ValueError('Probe/decoder did not expose all planned frame ordinals')
    durations=[]
    for f in frames:
        value=f.get('duration',f.get('pkt_duration'))
        durations.append(float(int(value)*tick) if value is not None else np.nan)
    last_duration=durations[-1]
    # A following frame or the explicitly declared duration of the last frame
    # must establish coverage. Never manufacture a duration from nominal FPS.
    covered=relative[-1]>=window-tolerance or (
        np.isfinite(last_duration) and last_duration>0 and relative[-1]+last_duration>=window-tolerance)
    if not covered:
        raise ValueError('Native timestamps do not establish complete window coverage')
    relevant=np.where(relative<window-tolerance)[0]
    stop=min(int(relevant[-1])+2,len(relative))
    native_dt=np.diff(relative[:stop])
    interval_error=float(np.max(np.abs(native_dt-1/fps)))
    selected=relative[indices]
    nominal=indices/fps
    phase_error=float(np.max(np.abs(selected-nominal)))
    regular=interval_error<=tolerance
    alignment=phase_error<=tolerance
    observations=[dict(frame_id=int(i),native_timestamp_s=float(t),nominal_timestamp_s=float(n),
                       timestamp_error_s=float(t-n)) for i,t,n in zip(indices,selected,nominal)]
    return dict(status='passed' if regular and alignment else 'requires_timestamp_policy',
                native_start_pts_s=float(pts[0]),native_time_base=stream['time_base'],
                nominal_fps=fps,declared_avg_frame_rate=stream.get('avg_frame_rate'),
                declared_r_frame_rate=stream.get('r_frame_rate'),
                window_s=window,probe_frames=len(frames),planned_samples=len(indices),
                tolerance_s=tolerance,max_interval_error_s=interval_error,
                max_sample_timestamp_error_s=phase_error,
                max_sampling_grid_error_s=float(np.max(np.abs(selected-np.arange(len(indices))/sampling['sample_fps']))),
                regular_cadence_in_window=bool(regular),nominal_time_alignment=bool(alignment),
                observations=observations,
                scope='First observation window only; not a global CFR or duplicate-content certificate')


def probe(video, window_s):
    command=['ffprobe','-v','error','-threads','1','-select_streams','v:0',
             '-read_intervals',f'%+{window_s+.5}',
             '-show_entries','stream=time_base,avg_frame_rate,r_frame_rate,duration,start_time:'
                             'frame=best_effort_timestamp,duration,pkt_duration',
             '-of','json',str(video)]
    result=subprocess.run(command,capture_output=True,text=True,check=True,timeout=90)
    if result.stderr.strip():
        raise ValueError('Decoder diagnostic: '+result.stderr.strip()[:500])
    return json.loads(result.stdout),command


def run(packet, output):
    packet,output=Path(packet),Path(output)
    spec=load_protocol()
    binding=json.loads((packet/'packet.json').read_text())
    if binding['protocol_sha256']!=protocol_hash(spec):
        raise ValueError('Packet and protocol disagree')
    table=pd.read_csv(packet/'private/selection.csv')
    if table.empty or len(table)>40 or table.video_id.duplicated().any():
        raise ValueError('Audit is limited to the existing review packet, at most 40 distinct videos')
    eligible=table.df26_allowed_for_training.astype(str).str.lower().isin(['true','1'])
    from src.research.review import held_out
    if not eligible.all() or table.source_key.map(held_out).any():
        raise ValueError('Commercial or reserved test origins cannot enter development audit')
    version=subprocess.check_output(['ffprobe','-version'],text=True).splitlines()[0]
    private=json.loads((packet/'private/predictions.json').read_text())
    prediction_body={k:v for k,v in private.items() if k!='packet_id'}
    prediction_hash=hashlib.sha256(json.dumps(prediction_body,sort_keys=True).encode()).hexdigest()
    if private['packet_id']!=binding['packet_id'] or prediction_hash!=binding['predictions_sha256']:
        raise ValueError('Review predictions changed after packet preparation')
    if set(table.video_id)!={f['video_id'] for f in private['frames']}:
        raise ValueError('Selection differs from the bound review inventory')
    reports=[];samples=[];reused=0
    for number,row in enumerate(table.to_dict('records'),1):
        video=Path(row['storage_path'])
        if not video.is_absolute():video=ROOT/video
        fingerprint=dict(video_sha256=sha256(video),protocol_sha256=protocol_hash(spec),
                         code_sha256=sha256(__file__),ffprobe=version)
        original_hashes={f['video_sha256'] for f in private['frames'] if f['video_id']==row['video_id']}
        if original_hashes!={fingerprint['video_sha256']}:
            raise ValueError('Video differs from the file used in the review packet')
        cache=output/'per_video'/f"{hashlib.sha256(row['video_id'].encode()).hexdigest()}.json"
        previous=json.loads(cache.read_text()) if cache.exists() else None
        if previous and previous.get('fingerprint')==fingerprint:
            report=previous;reused+=1
        else:
            command=None
            try:
                payload,command=probe(video,spec['sampling']['sampling_window_s'])
                result=analyze(payload,get_video_properties(video),spec['sampling'])
            except (ValueError,KeyError,OverflowError,subprocess.SubprocessError) as error:
                result=dict(status='failed',reason=str(error))
                payload=None
            report=dict(video_id=row['video_id'],role=row['role'],source_key=row['source_key'],
                        fingerprint=fingerprint,command=command,analysis=result)
            if payload is not None:write_json(payload,cache.with_suffix('.probe.json'))
            write_json(report,cache)
        result=report['analysis']
        packet_frames={int(f['frame_id']):f['time_s'] for f in private['frames'] if f['video_id']==row['video_id']}
        observations=result.get('observations',[])
        packet_errors=[abs(o['native_timestamp_s']-packet_frames[o['frame_id']]) for o in observations if o['frame_id'] in packet_frames]
        reports.append(dict(video_id=row['video_id'],label=row['label'],scenario=row['df26_scenario'],
                            generator=row['df26_generator_family'],role=row['role'],
                            status=result['status'],reason=result.get('reason',''),
                            max_packet_timestamp_error_s=max(packet_errors) if packet_errors else np.nan,
                            **{k:v for k,v in result.items() if k not in ['observations','status','reason','scope']}))
        samples.extend(dict(video_id=row['video_id'],**o) for o in observations)
        print(f"Timestamp audit: {number}/{len(table)} ({result['status']})",flush=True)
    audit=pd.DataFrame(reports)
    write_dataframe_atomic(audit,output/'video_audit.csv')
    write_dataframe_atomic(pd.DataFrame(samples),output/'sample_timestamps.parquet')
    for name in ['label','scenario','generator']:
        write_dataframe_atomic(audit.groupby([name,'status'],dropna=False).size().rename('videos').reset_index(),output/f'by_{name}.csv')
    annotations=sorted(p.name for p in packet.glob('*.json') if p.name!='packet.json')
    summary=dict(status='pilot_timestamps_passed' if audit.status.eq('passed').all() else 'requires_follow_up',
                 videos=len(audit),reused=reused,counts=audit.status.value_counts().to_dict(),
                 protocol_sha256=protocol_hash(spec),packet_id=binding['packet_id'],
                 selection_sha256=sha256(packet/'private/selection.csv'),ffprobe=version,
                 code_sha256=sha256(__file__),
                 human_annotation_files_in_packet=annotations,
                 human_review_status='not_certified_by_timestamp_audit',
                 limitation='Review-packet development sample only; no claims about all DF26, whole-video CFR, content duplicates or spatial accuracy')
    write_json(summary,output/'summary.json')
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet',type=Path,default=ROOT/'data/reviews/regions_v3_20261115')
    p.add_argument('--output',type=Path,default=ROOT/'data/reports/method_freeze/timestamps_20261123')
    a=p.parse_args()
    print(json.dumps(run(a.packet,a.output),indent=2))


if __name__=='__main__':main()
