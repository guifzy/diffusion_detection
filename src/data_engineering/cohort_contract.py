"""DF26 permissions derived from manifest metadata, never from measured signals."""

import pandas as pd

from src.research.review import held_out


def permission(values):
    encoded=values.astype(str).str.lower()
    if not encoded.isin(['true','1','false','0']).all():
        raise ValueError('Invalid permission flag')
    return encoded.isin(['true','1'])


def contract(manifest):
    data=manifest.copy()
    keys=['video_id','df26_scenario','df26_clip_id','label','df26_generator_family','df26_generator_availability']
    if data.empty or data[keys].isna().any().any() or data.video_id.duplicated().any():
        raise ValueError('Missing or duplicate identity')
    source=data.df26_scenario.astype(str)+'/'+data.df26_clip_id.astype(str)
    reserved=source.map(held_out)
    real=data.label.eq('Real')
    fake=data.label.eq('Fake')
    open_fake=fake & data.df26_generator_availability.eq('open_weight')
    commercial=fake & data.df26_generator_availability.eq('commercial')
    fit=permission(data.df26_allowed_for_training)
    infer=permission(data.df26_allowed_for_evaluation)
    if (commercial & fit).any():
        raise ValueError('Commercial video marked trainable: inconsistent governance')
    if (not ((real & data.df26_generator_availability.isin(['unknown','real'])) | open_fake | commercial).all()
            or data.groupby('df26_generator_family').df26_generator_availability.nunique().gt(1).any()):
        raise ValueError('Inconsistent DF26 governance')
    folds=[]
    for family in sorted(data.loc[fake,'df26_generator_family'].unique()):
        same=data.df26_generator_family.eq(family)
        train=~reserved & fit & (real | (open_fake & ~same))
        test=reserved & infer & (real | (fake & same))
        frame=data[['video_id','label','df26_generator_family']].copy()
        frame['source_key']=source
        frame['family']=family
        frame['partition']='excluded'
        frame.loc[train,'partition']='train'
        frame.loc[test,'partition']='inference'
        folds.append(frame)
    if not folds:
        raise ValueError('No generator families')
    return pd.concat(folds,ignore_index=True)
