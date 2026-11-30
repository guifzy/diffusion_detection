"""Paired development-only P6 comparison; never selects a release architecture."""

import argparse
import json

import numpy as np
import pandas as pd

from src.ml.regional_fusion import Ridge, fit_fusion_variants
from src.research.protocol import ROOT, load_protocol, sha256
from src.research.regional_development import OUTPUT
from src.research.regional_development_report import collect_pilot
from src.research.review import held_out
from src.shared.core.io_utils import write_dataframe_atomic, write_json

ARMS=('A_pooling','B_region_columns','C_specialists','D_relations','Q_availability')
VALUES_ARM='E_relations_without_flags'
TIE_ATOL=1e-12


def matrices(blocks,related):
    wide=pd.concat([frame.add_prefix(kind+'__') for kind,frame in blocks.items()],axis=1)
    stacked=pd.concat(blocks,names=['region_type','video_id'])
    pooled=stacked.groupby(level='video_id').median().reindex(related.index)
    quality=pd.DataFrame({kind:frame.notna().mean(axis=1) for kind,frame in blocks.items()})
    quality=quality.join(related.notna().astype(float))
    return {ARMS[0]:pooled,ARMS[1]:wide,ARMS[4]:quality}


def tabular_score(matrix, train, test, settings, quality=False):
    x=matrix.loc[train.index].dropna(how='all')
    y=train.label.loc[x.index].eq('Fake')
    out=pd.Series(np.nan,index=test)
    if y.nunique()!=2:
        return out
    model=Ridge.fit(x,y,*settings)
    if model is None:
        if quality:
            out[:]=.5  # Equal class weighting with no nonconstant quality inputs.
        return out
    target=matrix.loc[test]
    valid=target[model.prep.columns_].notna().any(axis=1)
    out.loc[valid]=model.predict(target.loc[valid])
    return out


def match_availability(blocks,related,meta):
    """Diagnostic only: retain a value only if both videos in its pair have it."""
    def matched(frame):
        return frame.where(frame.notna().groupby(meta.source_key).transform('all'))
    return {kind:matched(frame) for kind,frame in blocks.items()},matched(related)


def predict(blocks,related,meta,spec, *, diagnostic=False, matched=False):
    allowed=meta.df26_allowed_for_training.astype(str).str.lower().isin(['true','1'])
    if not allowed.all() or meta.df26_generator_availability.eq('commercial').any() or meta.source_key.map(held_out).any():
        raise ValueError('Comparison is restricted to eligible development origins')
    counts=meta.groupby(['source_key','label']).size().unstack(fill_value=0)
    if set(counts.columns)!={'Real','Fake'} or not counts.eq(1).all().all() or len(counts)<3:
        raise ValueError('Require at least three origins, each with one real and one fake')
    if not related.index.equals(meta.index) or any(not block.index.equals(meta.index) for block in blocks.values()):
        raise ValueError('Matrices and manifest must have matching video indexes')
    if matched:
        blocks,related=match_availability(blocks,related,meta)
    pre=spec['preprocessing']
    settings=(pre['min_coverage'],pre['clip'],spec['estimator']['penalty'])
    tabular=matrices(blocks,related)
    scores=[]; assignments=[]
    for held in sorted(counts.index):
        train=meta[meta.source_key.ne(held)]
        test=meta[meta.source_key.eq(held)]
        train_blocks={k:v.loc[train.index] for k,v in blocks.items()}
        test_blocks={k:v.loc[test.index] for k,v in blocks.items()}
        inner={origin:i % spec['evaluation']['inner_folds']
               for i,origin in enumerate(sorted(train.source_key.unique()))}
        for origin in sorted(counts.index):
            assignments.append(dict(held_origin=held,source_key=origin,partition='test' if origin==held else 'train',
                                    inner_fold=inner.get(origin)))
        series={name:tabular_score(table,train,test.index,settings,quality=name==ARMS[4])
                for name,table in tabular.items()}
        arms=list(ARMS[2:4])+([VALUES_ARM] if diagnostic else [])
        variants=[(False,True),(True,True)]+([(True,False)] if diagnostic else [])
        models,_=fit_fusion_variants(train_blocks,related.loc[train.index],train,inner,variants,
                                     coverage=settings[0],clip=settings[1],penalty=settings[2])
        for arm,model in zip(arms,models):
            series[arm]=model.predict(test_blocks,related.loc[test.index])
        fold=test[['source_key','label','df26_generator_family']].join(pd.DataFrame(series))
        scores.append(fold)
        print(f'P6: {len(scores)}/{len(counts)} origens avaliadas',flush=True)
    return pd.concat(scores).sort_index(),pd.DataFrame(assignments)


def summarize(scores, repeats, seed):
    arms=list(ARMS)+([VALUES_ARM] if VALUES_ARM in scores else [])
    real=scores[scores.label.eq('Real')].set_index('source_key')[arms]
    fake=scores[scores.label.eq('Fake')].set_index('source_key')[arms].reindex(real.index)
    delta=fake-real
    # Paired ranking within the same origin/fold, unaffected by score offsets across folds.
    concordance=(delta.gt(TIE_ATOL).astype(float)+.5*delta.abs().le(TIE_ATOL)).where(delta.notna())
    common=concordance.dropna()
    out=[]
    for arm in arms:
        sample=concordance[arm].dropna()
        out.append(dict(arm=arm,videos_scored=int(scores[arm].notna().sum()),videos_total=len(scores),
                        origins_scored=len(sample),origins_total=len(delta),
                        concordance_available=sample.mean(),common_origins=len(common),
                        concordance_common=common[arm].mean()))
    result=paired_delta(concordance[ARMS[3]],concordance[ARMS[2]],repeats,seed,'mean_delta_D_minus_C')
    return pd.DataFrame(out),concordance.reset_index(),result


def paired_delta(left,right,repeats,seed,name='mean_delta'):
    delta=(left-right).dropna().to_numpy()
    result=dict(paired_origins=len(delta),percentile_95=None)
    result[name]=None
    if len(delta):
        rng=np.random.default_rng(seed)
        draws=rng.choice(delta,size=(repeats,len(delta)),replace=True).mean(axis=1)
        result[name]=float(delta.mean())
        result['percentile_95']=np.quantile(draws,[.025,.975]).tolist()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds',type=int,choices=[1,2,3],default=2)
    args=parser.parse_args()
    output=OUTPUT/f'p6_rounds{args.rounds}'
    spec=load_protocol()
    meta,blocks,related,provenance=collect_pilot(spec,args.rounds,output)
    if args.rounds==3:
        matched_blocks,matched_relations=match_availability(blocks,related,meta)
        masks=[]
        for block,table,after in [(kind,frame,matched_blocks[kind]) for kind,frame in blocks.items()]+[
                ('relations',related,matched_relations)]:
            for label in ('Real','Fake'):
                rows=meta.label.eq(label)
                masks.append(dict(block=block,label=label,
                                  before=int(table.loc[rows].notna().to_numpy().sum()),
                                  after=int(after.loc[rows].notna().to_numpy().sum())))
        write_dataframe_atomic(pd.DataFrame(masks),output/'matching_coverage.csv')
    for mode in (['original','matched'] if args.rounds==3 else ['original']):
        destination=output/mode if args.rounds==3 else output
        print(f'P6 mode: {mode}',flush=True)
        scores,assignments=predict(blocks,related,meta,spec,diagnostic=args.rounds==3,matched=mode=='matched')
        repeats,seed=spec['evaluation']['bootstrap_repeats'],spec['evaluation']['seed']
        metrics,pairs,primary=summarize(scores,repeats,seed)
        if mode=='matched' and not pairs[ARMS[4]].dropna().eq(.5).all():
            raise ValueError('Availability-only control must tie each pair after matching')
        diagnostics={}
        if args.rounds==3:
            diagnostics=dict(E_minus_C=paired_delta(pairs[VALUES_ARM],pairs[ARMS[2]],repeats,seed),
                             D_minus_E=paired_delta(pairs[ARMS[3]],pairs[VALUES_ARM],repeats,seed))
        for name,artifact in [('predictions',scores.reset_index()),('fold_assignments',assignments),
                              ('metrics',metrics),('pair_concordance',pairs)]:
            write_dataframe_atomic(artifact,destination/f'{name}.csv')
        write_json(dict(**provenance,comparison_code_sha256=sha256(__file__),
                        fusion_code_sha256=sha256(ROOT/'src/ml/regional_fusion.py'),primary=primary,
                        preprocessing_code_sha256=sha256(ROOT/'src/ml/preprocessing.py'),diagnostics=diagnostics,
                        repeats=repeats,seed=seed,mode=mode,
                        endpoint='within-origin pair concordance on common support; ties count as 0.5',
                        tie_absolute_tolerance=TIE_ATOL,
                        status='exploratory_only_no_architecture_selection'),destination/'summary.json')
        print(metrics.to_string(index=False),flush=True)
        print(json.dumps(primary,indent=2),flush=True)


if __name__=='__main__':
    main()
