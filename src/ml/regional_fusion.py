"""Development stacking: group-held-out regional scores, then regularized fusion."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.preprocessing import RobustPreprocessor
from src.ml.regional import REGION_TYPES, RELATIONS, relation_name
from src.shared.core.io_utils import write_json

RELATION_NAMES = tuple(relation_name(a,b,k,op) for a,b,k,op,_ in RELATIONS)


def design(regional, relations, video_ids, feature_columns):
    """Use explicit descriptor/relationship columns; never encode IDs as inputs."""
    if not video_ids.is_unique or video_ids.hasnans:
        raise ValueError('Video IDs must be unique and present')
    if not regional.region_type.isin(REGION_TYPES).all():
        raise ValueError('Unexpected region type')
    if regional.duplicated(['video_id','region_type']).any():
        raise ValueError('Duplicate video/region row')
    if not relations.relation.isin(RELATION_NAMES).all():
        raise ValueError('Unexpected relation name')
    # Multiple valid track summaries receive equal weight within a relation.
    related = relations.groupby(['video_id','relation']).value.median().unstack()
    related = related.reindex(index=video_ids,columns=RELATION_NAMES)
    blocks = {
        kind:regional.loc[regional.region_type.eq(kind)].set_index('video_id')
        .reindex(video_ids)[list(feature_columns)].replace([np.inf,-np.inf],np.nan)
        for kind in REGION_TYPES
    }
    return blocks, related.replace([np.inf,-np.inf],np.nan)


@dataclass
class Ridge:
    prep: RobustPreprocessor
    coefficients: np.ndarray

    @classmethod
    def fit(cls, x, y, coverage, clip, penalty):
        prep = RobustPreprocessor(coverage,clip).fit(x)
        if not prep.columns_:
            return None
        values = prep.transform(x).to_numpy()
        target = y.to_numpy(dtype=float)
        weights = np.where(target==1,.5/target.sum(),.5/(len(target)-target.sum()))
        mean_x = np.average(values,axis=0,weights=weights)
        mean_y = np.average(target,weights=weights)
        design = np.sqrt(weights[:,None])*(values-mean_x)
        response = np.sqrt(weights)*(target-mean_y)
        # Weighted centering leaves the intercept unpenalized. Solve in sample
        # space for wide tables instead of allocating a feature-square matrix.
        if design.shape[1]>design.shape[0]:
            gram=design@design.T+penalty*np.eye(design.shape[0])
            slopes=design.T@np.linalg.solve(gram,response)
        else:
            gram=design.T@design+penalty*np.eye(design.shape[1])
            slopes=np.linalg.solve(gram,design.T@response)
        beta=np.r_[mean_y-mean_x@slopes,slopes]
        return cls(prep,beta)

    def predict(self,x):
        transformed = self.prep.transform(x).to_numpy()
        return pd.Series(self.coefficients[0]+transformed@self.coefficients[1:],index=x.index)


def _train_experts(blocks, labels, ids, settings):
    models = {}
    for kind,block in blocks.items():
        x = block.loc[ids].dropna(how='all')
        y = labels.loc[x.index]
        models[kind] = Ridge.fit(x,y,*settings) if y.nunique()==2 else None
    return models


def _score_experts(models, blocks, ids):
    scores = pd.DataFrame(np.nan,index=ids,columns=REGION_TYPES)
    for kind,model in models.items():
        if model is not None:
            x = blocks[kind].loc[ids]
            observed = x[model.prep.columns_].notna().any(axis=1)
            scores.loc[observed,kind] = model.predict(x.loc[observed])
    return scores


def _fusion_inputs(scores, relations, relation_availability=True):
    values = scores.add_prefix('score__').join(relations,validate='one_to_one')
    flags = values if relation_availability else values.iloc[:,:scores.shape[1]]
    return values,values.join(flags.notna().astype(float).add_prefix('available__'))


@dataclass
class RegionalFusion:
    experts: dict
    ridge: Ridge | None
    use_relations: bool
    relation_availability: bool = True

    def save(self,path):
        path=Path(path)
        path.mkdir(parents=True,exist_ok=True)
        models={**self.experts,'fusion':self.ridge}
        coefficients={}
        for name,model in models.items():
            if model is not None:
                model.prep.save(path/f'{name}.json')
                coefficients[name]=model.coefficients.tolist()
        write_json(dict(version=1,use_relations=self.use_relations,relation_availability=self.relation_availability,
                        coefficients=coefficients),path/'model.json')

    @classmethod
    def load(cls,path):
        path=Path(path)
        state=json.loads((path/'model.json').read_text())
        if state['version']!=1:
            raise ValueError('Unknown regional fusion version')
        coefficients=state['coefficients']
        def read(name):
            if name not in coefficients:
                return None
            prep=RobustPreprocessor.load(path/f'{name}.json')
            beta=np.asarray(coefficients[name],dtype=float)
            if beta.shape!=(len(prep.columns_)+1,) or not np.isfinite(beta).all():
                raise ValueError('Invalid coefficient vector')
            return Ridge(prep,beta)
        return cls({kind:read(kind) for kind in REGION_TYPES},read('fusion'),state['use_relations'],
                   state.get('relation_availability',True))

    def predict(self,blocks,related):
        scores = _score_experts(self.experts,blocks,related.index)
        values,x = _fusion_inputs(scores,related if self.use_relations else related.iloc[:,:0],
                                  self.relation_availability)
        out = pd.Series(np.nan,index=x.index,name='score')
        if self.ridge is not None:
            retained_values = values.columns.intersection(self.ridge.prep.columns_)
            observed = values[retained_values].notna().any(axis=1)
            out.loc[observed] = self.ridge.predict(x.loc[observed])
        return out


def fit_fusion(blocks, related, training, fold_by_source, *, coverage=.6, clip=10.,
               penalty=1., use_relations=True):
    models,scores=fit_fusion_variants(blocks,related,training,fold_by_source,[(use_relations,True)],
                                     coverage=coverage,clip=clip,penalty=penalty)
    return models[0],scores


def fit_fusion_variants(blocks, related, training, fold_by_source, variants, *, coverage=.6, clip=10.,
                        penalty=1.):
    """All rows belong to outer training; OOF fits exclude the entire held origin."""
    for block in [*blocks.values(), related]:
        if not block.index.equals(training.index):
            raise ValueError('Training projections and metadata must have identical video indexes')
    if not training.index.is_unique or training.index.hasnans or training.source_key.isna().any():
        raise ValueError('Training keys must be present and video IDs unique')
    allowed = training.df26_allowed_for_training.astype(str).str.lower().isin(['true','1'])
    if not allowed.all() or training.df26_generator_availability.eq('commercial').any():
        raise ValueError('Evaluation-only videos cannot fit fusion')
    if not training.label.isin(['Real','Fake']).all() or training.label.nunique()!=2:
        raise ValueError('Fusion training requires both classes and valid labels')
    folds = training.source_key.map(fold_by_source)
    if folds.isna().any() or folds.nunique()<2:
        raise ValueError('Every training origin needs an assignment and at least two folds are required')
    if not np.isfinite(penalty) or penalty<=0:
        raise ValueError('Ridge penalty must be positive and finite')
    y = training.label.eq('Fake')
    settings = (coverage,clip,penalty)
    scores = pd.DataFrame(np.nan,index=training.index,columns=REGION_TYPES)
    for fold in folds.unique():
        ids,held = training.index[folds.ne(fold)],training.index[folds.eq(fold)]
        if y.loc[ids].nunique()!=2:
            raise ValueError('Every inner training fold needs both classes')
        experts = _train_experts(blocks,y,ids,settings)
        scores.loc[held] = _score_experts(experts,blocks,held)
    experts = _train_experts(blocks,y,training.index,settings)
    models=[]
    for use_relations,relation_availability in variants:
        values,x = _fusion_inputs(scores,related if use_relations else related.iloc[:,:0],relation_availability)
        observed = values.notna().any(axis=1)
        ridge = Ridge.fit(x.loc[observed],y.loc[observed],*settings) if y.loc[observed].nunique()==2 else None
        models.append(RegionalFusion(experts,ridge,use_relations,relation_availability))
    return models,scores
