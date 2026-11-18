"""Development-only track audit and matched regional ablation before freezing."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import yaml

from eda.df26_eda import _holdout, _weighted_auc, source_bootstrap
from eda.robust_comparison import ridge
from src.data_engineering.datasets.robust import file_hash
from src.shared.core.io_utils import write_dataframe_atomic, write_json
from src.shared.core.paths import metadata_path_for_video


logger = logging.getLogger(__name__)
SPATIAL_PREFIXES = ("lbp_", "sobel_", "lap_", "sift_", "patch_", "residual_", "fft_", "photo_", "shadow_")
META = ["target_label", "df26_scenario", "df26_clip_id", "df26_generator_family",
        "df26_generator_availability", "df26_allowed_for_training"]


def development_data(candidate):
    data = pd.read_parquet(Path(candidate) / "gold_training_dataset.parquet")
    if data.df26_generator_availability.eq("commercial").any():
        raise ValueError("Commercial data cannot enter the freeze audit")
    data["source_key"] = data.df26_scenario.astype(str) + "/" + data.df26_clip_id.astype(str)
    data = data[~data.source_key.map(_holdout)].copy()
    if data[META[:3]].isna().any().any():
        raise ValueError("Missing origin or class")
    return data


def primary_faces(data):
    faces = data[data.region_type.eq("rosto_completo")].copy()
    return (faces.sort_values(["video_id", "n_frames", "region"], ascending=[True, False, True])
            .drop_duplicates("video_id").set_index("video_id"))


def bbox_iou(left, right):
    a, b = np.asarray(left, float), np.asarray(right, float)
    width, height = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0)
    intersection = width * height
    denominator = np.prod(np.maximum(a[2:] - a[:2], 0)) + np.prod(np.maximum(b[2:] - b[:2], 0)) - intersection
    return float(intersection / denominator) if denominator > 0 else 0.


def track_screening(data):
    """Inventory of ambiguity, not an estimate of detection error prevalence."""
    faces = data[data.region_type.eq('rosto_completo')].copy()
    faces['at_maximum'] = faces.n_frames.eq(faces.groupby('video_id').n_frames.transform('max'))
    return faces.groupby('video_id').agg(
        face_tracks=('region', 'size'),
        longest_tied_candidates=('at_maximum', 'sum'),
        longest_frames=('n_frames', 'max'),
        short_tracks=('n_frames', lambda values: int(values.lt(8).sum())),
    ).reset_index()


def choose_audit_sample(data, policy):
    faces = data[data.region_type.eq("rosto_completo")].copy()
    faces["stratum"] = np.where(faces.n_frames.lt(8), "short", "control")
    faces["sample_order"] = (faces.video_id.astype(str) + "/" + faces.region.astype(str)).map(
        lambda s: hashlib.sha256(f"track-audit:{policy['seed']}:{s}".encode()).hexdigest())
    selected = []
    used_videos = set()
    for (_, _, stratum), group in faces.groupby(["target_label", "df26_scenario", "stratum"], sort=True):
        limit = policy["short_per_stratum"] if stratum == "short" else policy["controls_per_stratum"]
        chosen = group[~group.video_id.isin(used_videos)].sort_values("sample_order").drop_duplicates("video_id").head(limit)
        used_videos.update(chosen.video_id)
        selected.append(chosen)
    result = pd.concat(selected).sort_values("sample_order").reset_index(drop=True)
    result["case_id"] = [f"case_{i+1:02d}" for i in range(len(result))]
    return result


def track_metadata_audit(records, region, primary_region):
    entries = []
    coexisting, duplicate = 0, 0
    for index, record in enumerate(records):
        faces = [r for r in record.get("regions", []) if r.get("region_type") == "rosto_completo"]
        target = next((r for r in faces if r.get("region") == region), None)
        if target is None:
            continue
        others = [r for r in faces if r.get("region") != region]
        overlap = max((bbox_iou(target["bbox"], r["bbox"]) for r in others), default=0.)
        coexisting += bool(others)
        duplicate += overlap >= .5
        entries.append({"metadata_position": index, "frame_id": record["frame_id"],
                        "timestamp_s": record["timestamp_s"], "bbox": target["bbox"],
                        "source": target.get("source", "unknown"), "max_simultaneous_iou": overlap})
    if not entries:
        return {"status": "region_missing_in_metadata"}, []
    return {"status": "metadata_audited", "observed_frames": len(entries),
            "is_primary": region == primary_region,
            "coexisting_face_frames": coexisting, "overlap_ge_05_frames": duplicate,
            "first_t_s": entries[0]["timestamp_s"], "last_t_s": entries[-1]["timestamp_s"],
            "triage": "overlapping_detection_candidate" if duplicate else "requires_visual_review"}, entries


def render_case(row, records, entries, primary_region, output):
    positions = [e["metadata_position"] for e in entries]
    chosen = sorted(set([max(positions[0]-1, 0), positions[0], positions[len(positions)//2],
                         positions[-1], min(positions[-1]+1, len(records)-1)]))
    capture = cv2.VideoCapture(row.storage_path)
    fig, axes = plt.subplots(2, len(chosen), figsize=(4*len(chosen), 6), squeeze=False)
    thumb = None
    for column, position in enumerate(chosen):
        record = records[position]
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(record["frame_id"]))
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot read audit frame: {row.case_id}/{record['frame_id']}")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = [r for r in record.get("regions", []) if r.get("region_type") == "rosto_completo"]
        focus = next((r for r in faces if r.get("region") == row.region), None)
        dominant = next((r for r in faces if r.get("region") == primary_region), None)
        box = (focus or dominant or {"bbox": [0, 0, frame.shape[1], frame.shape[0]]})["bbox"]
        x1, y1, x2, y2 = box
        pad = max(x2-x1, y2-y1) * .35
        crop = [max(0, int(x1-pad)), max(0, int(y1-pad)), min(frame.shape[1], int(x2+pad)), min(frame.shape[0], int(y2+pad))]
        for line in range(2):
            ax = axes[line, column]
            ax.imshow(rgb)
            for face in faces:
                a,b,c,d = face["bbox"]
                color = "#b42087" if face.get("region") == row.region else ("#087e8b" if face.get("region") == primary_region else "#aaaaaa")
                ax.add_patch(Rectangle((a,b),c-a,d-b,fill=False,color=color,linewidth=2))
                ax.text(a,b-4,face.get("track_id",""),color=color,fontsize=8,backgroundcolor="white",clip_on=True)
            if line:
                ax.set_xlim(crop[0], crop[2]); ax.set_ylim(crop[3], crop[1])
            ax.axis("off")
            if not line:
                ax.set_title(f"frame {record['frame_id']} / t={record['timestamp_s']:.2f}s", fontsize=10)
        if focus is not None and thumb is None:
            thumb = rgb[crop[1]:crop[3],crop[0]:crop[2]].copy()
    capture.release()
    fig.suptitle(f"{row.case_id}: magenta = track auditado; verde = principal", fontsize=11)
    fig.tight_layout(); fig.savefig(output / f"{row.case_id}.png",dpi=120); plt.close(fig)
    return thumb


def audit(candidate, metadata_dir, output, policy):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    data = development_data(candidate)
    primary = primary_faces(data)
    screening = track_screening(data)
    write_dataframe_atomic(screening, output / 'track_screening.csv')
    temporal = [c for c in data if c.startswith("temporal__")]
    empty = data[temporal].isna().all(axis=1)
    track_stats = data[["video_id", "region", "region_type", "track_id", "n_frames", "target_label", "source_key"]].copy()
    track_stats["all_temporal_missing"] = empty
    track_stats["belongs_to_primary_face"] = data.track_id.astype(str).eq(data.video_id.map(primary.track_id).astype(str))
    write_dataframe_atomic(track_stats, output / "development_track_inventory.parquet")
    counts = (track_stats.groupby(["region_type", "target_label", "belongs_to_primary_face"])
              .agg(rows=("video_id","size"), short_rows=("n_frames",lambda x:int(x.lt(8).sum())),
                   temporal_missing=("all_temporal_missing","sum"), median_frames=("n_frames","median")).reset_index())
    write_dataframe_atomic(counts, output / "track_counts.csv")
    selected = choose_audit_sample(data, policy)
    rows, thumbs = [], []
    for row in selected.itertuples():
        path = metadata_path_for_video(Path(row.storage_path), Path(metadata_dir), row.video_id)
        records = json.loads(path.read_text())
        result, entries = track_metadata_audit(records, row.region, primary.loc[row.video_id,"region"])
        rows.append({**row._asdict(), **result, "metadata_path": str(path), "metadata_sha256": file_hash(path),
                     "visual_assessment": "pending", "reviewer": "unassigned"})
        if entries:
            thumbs.append((row.case_id, render_case(row,records,entries,primary.loc[row.video_id,"region"],output)))
    write_dataframe_atomic(pd.DataFrame(rows).drop(columns=["Index","sample_order"],errors="ignore"), output / "sample_inventory.csv")
    for start in range(0,len(thumbs),6):
        fig,axes=plt.subplots(2,3,figsize=(12,8))
        for ax, (case_id, thumb) in zip(axes.flat, thumbs[start:start+6]):
            ax.imshow(thumb); ax.set_title(case_id); ax.axis('off')
        for ax in list(axes.flat)[len(thumbs[start:start+6]):]: ax.axis('off')
        fig.tight_layout();fig.savefig(output/f'contact_{start//6+1:02d}.png',dpi=130);plt.close(fig)
    summary={"status":"development_audit_complete_visual_review_pending", "videos":data.video_id.nunique(),
             "origins":data.source_key.nunique(),"rows":len(data),"sample_cases":len(rows),
             "all_temporal_missing_rows":int(empty.sum()),
             "primary_face_min_frames":int(primary.n_frames.min()),
             "primary_face_median_frames":float(primary.n_frames.median()),
             "videos_with_multiple_face_tracks":int(screening.face_tracks.gt(1).sum()),
             "videos_with_longest_track_tie":int(screening.longest_tied_candidates.gt(1).sum()),
             "policy":policy,"code_sha256":file_hash(__file__),"commercial_used":False,
             "notes":["Geometric triage is not visual ground truth", "Case images hide class labels; inventory is not blinded",
                      "Only clips from the existing development-origin partition were inspected"]}
    write_json(summary,output/'summary.json')
    return summary


def signal_columns(frame, target_only=False):
    columns=[c for c in frame if c.startswith(SPATIAL_PREFIXES + ('temporal__',))]
    return [c for c in columns if '_face_' in c] if target_only else columns


def assemble_views(data, support, policy):
    primary=primary_faces(data)
    features=signal_columns(data)
    target=signal_columns(data,True)
    identity=data.groupby('video_id')[META+['source_key']].first()
    dominant=data[data.track_id.astype(str).eq(data.video_id.map(primary.track_id).astype(str)) | data.region_type.eq('fundo')]
    def pooled(frame):
        return frame.groupby(['video_id','region_type'])[features].median().groupby('video_id').median()
    face=primary[target].reindex(identity.index)
    background=data[data.region_type.eq('fundo')].set_index('video_id')
    if not background.index.is_unique: raise ValueError('Ambiguous global background')
    background_values=background[target].reindex(identity.index)
    temporal=[c for c in target if c.startswith('temporal__')]
    matched=(primary.n_frames.reindex(identity.index).eq(policy['matched_frames'])
             & background.n_frames.reindex(identity.index).eq(policy['matched_frames'])
             & face[temporal].notna().mean(axis=1).ge(policy['min_temporal_fraction'])
             & background_values[temporal].notna().mean(axis=1).ge(policy['min_temporal_fraction']))
    matched_ids=identity.index[matched]
    views={'pooled_all_regions':pooled(data), 'dominant_track_regions':pooled(dominant),
           'face_target_full':face, 'background_target_full':background_values,
           'face_target_matched':face.loc[matched_ids], 'background_target_matched':background_values.loc[matched_ids],
           'fusion_target_matched':pd.concat([face.loc[matched_ids].add_prefix('face__'),background_values.loc[matched_ids].add_prefix('context__')],axis=1)}
    # Raising the support threshold only masks existing summaries; it does not change their values.
    for threshold in policy['support_sensitivity']:
        masked=dominant.copy()
        indexed=support.set_index(['video_id','region'])
        keys=pd.MultiIndex.from_frame(masked[['video_id','region']])
        for column in [c for c in features if c.startswith('temporal__')]:
            counter=column.removesuffix('_abs_median')+'_n_valid'
            counts=indexed[counter].reindex(keys).to_numpy()
            masked.loc[~(counts>=threshold),column]=np.nan
        views[f'dominant_support_{threshold}']=pooled(masked)
    output={}
    for name,values in views.items():
        columns=list(values)
        output[name]=(values.join(identity),columns)
    return output, matched_ids, primary


def is_temporal(column):
    return column.startswith('temporal__') or '__temporal__' in column


def compare(candidate, output, robust_policy, policy):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);(output/'models').mkdir(exist_ok=True)
    data=development_data(candidate)
    support=pd.read_parquet(Path(candidate)/'temporal_support.parquet')
    views,matched,primary=assemble_views(data,support,policy)
    write_dataframe_atomic(pd.DataFrame({'video_id':matched}),output/'matched_video_ids.csv')
    retention = data.drop_duplicates('video_id')[['video_id'] + META].copy()
    retention['matched'] = retention.video_id.isin(matched)
    retention = retention.groupby(['target_label', 'df26_scenario', 'df26_generator_family']).agg(
        available=('video_id', 'size'), retained=('matched', 'sum')).reset_index()
    retention['retention_fraction'] = retention.retained / retention.available
    write_dataframe_atomic(retention, output / 'matched_retention.csv')
    write_dataframe_atomic(primary.reset_index()[['video_id','region','track_id','n_frames']],output/'primary_tracks.csv')
    families=sorted(data.loc[data.df26_generator_availability.eq('open_weight'),'df26_generator_family'].unique())
    scores,metrics,members=[],[],[]
    for family in families:
        for name,(table,columns) in views.items():
            development=table[~table.df26_generator_family.eq(family)].copy()
            partitions=development.source_key.map(lambda s:int.from_bytes(hashlib.sha256(f"robust-inner:{robust_policy['seed']}:{s}".encode()).digest()[:8],'big')%robust_policy['inner_folds'])
            for inner in range(robust_policy['inner_folds']):
                train,test=development[partitions.ne(inner)],development[partitions.eq(inner)]
                if min(train.target_label.nunique(),test.target_label.nunique())<2: raise ValueError('Insufficient matched classes')
                if set(train.source_key)&set(test.source_key): raise ValueError('Source leakage')
                for partition,frame in (('train',train),('validation',test)):
                    entry=frame[['source_key','target_label']].reset_index()
                    entry['outer_family'],entry['view'],entry['inner_fold'],entry['partition']=family,name,inner,partition
                    members.append(entry)
                for mode in ('spatial','combined'):
                    selected=columns if mode=='combined' else [c for c in columns if not is_temporal(c)]
                    predicted,count,diagnostic=ridge(train,test,selected,output/'models'/f'{family}_{name}_{inner}_{mode}',robust_policy,robust_policy['clip'])
                    auc=_weighted_auc(test.target_label.eq('Fake').to_numpy(),predicted,np.ones(len(test)))
                    metrics.append({'outer_family':family,'view':name,'inner_fold':inner,'mode':mode,'auc':auc,'n_features':count,'n_train':len(train),'n_validation':len(test)})
                    result=test[['source_key','target_label','df26_generator_family']].reset_index()
                    result['outer_family'],result['view'],result['inner_fold'],result['mode'],result['score']=family,name,inner,mode,predicted
                    scores.append(result)
            logger.info('Coverage ablation: excluded %s / %s',family,name)
    predictions=pd.concat(scores,ignore_index=True)
    rows=[]
    for (family,name),group in predictions.groupby(['outer_family','view']):
        pivot=group.pivot(index=['video_id','source_key','target_label'],columns='mode',values='score')
        labels=pivot.index.get_level_values('target_label')=='Fake'
        weights=np.ones(len(pivot))
        values={m:pivot[m].to_numpy() for m in pivot}
        intervals=source_bootstrap(labels,values,pivot.index.get_level_values('source_key').to_numpy(),repeats=robust_policy['bootstrap_repeats'])
        a,b=(_weighted_auc(labels,values[m],weights) for m in ('spatial','combined'))
        rows.append({'outer_family':family,'view':name,'spatial_auc':a,'combined_auc':b,'delta':b-a,
                     'delta_ci_low':intervals['delta'][0],'delta_ci_high':intervals['delta'][1],
                     'n_videos':len(pivot),'n_real':int((~labels).sum()),'n_fake':int(labels.sum()),
                     'n_sources':len(set(pivot.index.get_level_values('source_key')))})
    result=pd.DataFrame(rows)
    write_dataframe_atomic(result,output/'coverage_comparison.csv')
    write_dataframe_atomic(predictions,output/'oof_predictions.parquet')
    write_dataframe_atomic(pd.DataFrame(metrics),output/'inner_metrics.csv')
    write_dataframe_atomic(pd.concat(members,ignore_index=True),output/'assignments.parquet')
    fig,ax=plt.subplots(figsize=(12,6))
    table=result.groupby('view')[['spatial_auc','combined_auc']].mean()
    table.plot.barh(ax=ax);ax.set(xlim=(0,1),xlabel='AUC OOF media; familias excluidas nao sao teste externo')
    fig.tight_layout();fig.savefig(output/'coverage_comparison.png',dpi=150);plt.close(fig)
    summary={'status':'internal_coverage_audit_complete','method_status':'not_frozen_pending_audit_decision',
             'development_videos':data.video_id.nunique(),'matched_videos':len(matched),
             'matched_sources':data.loc[data.video_id.isin(matched),'source_key'].nunique(),
             'policy':policy,'robust_policy':robust_policy,'commercial_used':False,
             'code_sha256':file_hash(__file__), 'candidate_sha256':file_hash(Path(candidate)/'gold_training_dataset.parquet'),
             'notes':['Face denotes target mask in historical feature names; target-only views exclude border/background descriptors',
                      'Matched videos have 25 sampled observations in both primary face and global background; valid descriptors may differ',
                      'Primary track is selected by frame count and stable region-name tie break, without class or model score',
                      'Support sensitivity masks counts below thresholds without rebuilding Gold',
                      'Bootstrap is conditional on fitted internal models; contrasts are exploratory and correlated']}
    write_json(summary,output/'summary.json')
    return result


def main():
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['audit','compare'])
    parser.add_argument('--candidate',type=Path,default=Path('data/df26/robust_v1'))
    parser.add_argument('--metadata-dir',type=Path,default=Path('data/df26/silver/face_metadata_json'))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--params',type=Path,default=Path('params.yaml'))
    args=parser.parse_args();params=yaml.safe_load(args.params.read_text())
    out=args.output or Path('data/reports/df26_freeze_audit')/args.mode
    if args.mode=='audit': print(audit(args.candidate,args.metadata_dir,out,params['freeze_audit']))
    else: print(compare(args.candidate,out,params['robust'],params['freeze_audit']).to_string(index=False))


if __name__=='__main__':main()
