"""Emenda 4: ensemble final (Ridge + Random Forest + boosting), treino, avaliacao pos-hoc e predicao.

    .venv-sensitivity/bin/python -m methodology.final_model train      # treina e salva o artefato
    .venv-sensitivity/bin/python -m methodology.final_model evaluate   # 7 folds, pos-hoc, uma execucao
    .venv-sensitivity/bin/python -m methodology.final_model predict VIDEO.mp4
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from methodology.model_sensitivity import _git, auroc, release_directory, select_and_fit
from methodology.secondary_metrics import oof_scores
from src.data_engineering.cohort_contract import contract
from src.data_engineering.final_candidate import MANIFEST
from src.ml.regional import regional_view
from src.ml.regional_fusion import Ridge
from src.research.protocol import ROOT, load_protocol, sha256
from src.research.review import held_out
from src.research.temporal_development import arm_tables
from src.shared.core.io_utils import write_dataframe_atomic, write_json

CONFIG = ROOT / 'methodology/final_model.yaml'
AMENDMENT = 'docs/emenda_modelo_final_ensemble.md'
SCRIPT = 'methodology/final_model.py'
# Duracoes fixas dos geradores abertos observadas na Emenda 3 (s) e FPS tipicos.
OPEN_GENERATOR_DURATIONS = (5.042, 5.062)


def load_config():
    return yaml.safe_load(CONFIG.read_text())


def fit_platt(oof, y):
    from sklearn.linear_model import LogisticRegression
    keep = np.isfinite(oof)
    return LogisticRegression(C=1e6, class_weight='balanced', max_iter=1000).fit(np.asarray(oof, float)[keep, None],
                                                                                np.asarray(y, bool)[keep])


class Member:
    """One scorer plus the Platt map that turns its raw score into a probability of 'Fake'."""

    def __init__(self, name, scorer, platt, config):
        self.name, self.scorer, self.platt, self.config = name, scorer, platt, config

    def raw(self, table):
        if self.name == 'ridge':
            out = pd.Series(np.nan, index=table.index)
            valid = table[self.scorer.prep.columns_].notna().any(axis=1)
            if valid.any():
                out.loc[valid] = self.scorer.predict(table.loc[valid])
            return out
        return self.scorer.predict(table, table.index)

    def probability(self, table):
        raw = self.raw(table)
        out = pd.Series(np.nan, index=table.index)
        ok = raw.notna()
        if ok.any():
            out.loc[ok] = self.platt.predict_proba(raw[ok].to_numpy()[:, None])[:, 1]
        return out


class FinalEnsemble:
    """Mean of the members' calibrated probabilities; abstains (NaN) only if every member abstains."""

    def __init__(self, members, columns, threshold, card):
        self.members, self.columns, self.threshold, self.card = members, columns, threshold, card

    def score(self, table):
        table = table.reindex(columns=self.columns)
        probs = pd.DataFrame({m.name: m.probability(table) for m in self.members})
        probs['ensemble'] = probs[[m.name for m in self.members]].mean(axis=1, skipna=True)
        probs['label'] = np.where(probs.ensemble.isna(), 'abstain', np.where(probs.ensemble >= self.threshold, 'Fake', 'Real'))
        return probs


def _population(manifest, plan, status, config):
    ids = plan.loc[plan.partition.ne('excluded'), 'video_id'].unique()
    ids = [v for v in ids if status.get(v) != 'failed']
    rows = manifest.set_index('video_id', drop=False).loc[ids].copy()
    rows['source_key'] = rows.df26_scenario.astype(str) + '/' + rows.df26_clip_id.astype(str)
    keep = rows.label.eq('Real') | rows.df26_generator_availability.eq('open_weight')
    if config['training']['include_commercial']:
        keep |= rows.df26_generator_availability.eq('commercial')
    if config['training']['exclude_reserved_origins']:
        keep &= ~rows.source_key.map(held_out)
    return rows[keep]


def ridge_reference(table, labels, scorer):
    """Media balanceada (50% reais, 50% falsos) dos sinais padronizados do treino: o 'video neutro' do Ridge.

    Ridge: score = 0,5 + soma de coef x (valor - media_balanceada), entao a contribuicao de cada sinal e exata e
    relativa a esse video neutro (nao ao video tipico do treino, que e 86% falso).
    """
    x = scorer.prep.transform(table.loc[labels.index]).to_numpy()
    y = labels.eq('Fake').to_numpy()
    w = np.where(y, .5 / y.sum(), .5 / (~y).sum())
    return pd.Series(np.average(x, axis=0, weights=w), index=scorer.prep.columns_)


def save_reference(table, train_rows, scorer, out):
    ref = ridge_reference(table, train_rows.label, scorer)
    (Path(out) / 'ridge_reference.json').write_text(json.dumps(ref.to_dict()))
    return ref


def training_data():
    config, spec = load_config(), load_protocol()
    directory = release_directory()
    export = directory / 'export'
    status = pd.read_csv(export / 'coverage.csv').set_index('video_id').status
    manifest = pd.read_csv(MANIFEST)
    plan = contract(manifest)
    catalog = pd.read_csv(ROOT / spec['representation']['inventory'])
    regional = regional_view(pd.read_parquet(export / 'gold_video_region_dataset.parquet'), catalog.gold_column.tolist())
    rows = _population(manifest, plan, status, config)
    table = arm_tables(regional, catalog, rows.index.tolist())[config['arm']].dropna(how='all')
    return table, rows.loc[table.index]


def reference():
    """Gera ridge_reference.json do modelo ja treinado, sem retreinar."""
    model = load_model()
    table, train_rows = training_data()
    ridge = next(m for m in model.members if m.name == 'ridge')
    save_reference(table, train_rows, ridge.scorer, ROOT / load_config()['output_dir'])


def train():
    config, spec = load_config(), load_protocol()
    seed, folds = spec['evaluation']['seed'], spec['evaluation']['inner_folds']
    pre = spec['preprocessing']
    settings = (pre['min_coverage'], pre['clip'], spec['estimator']['penalty'])
    directory = release_directory()
    export = directory / 'export'
    status = pd.read_csv(export / 'coverage.csv').set_index('video_id').status
    manifest = pd.read_csv(MANIFEST)
    plan = contract(manifest)
    catalog = pd.read_csv(ROOT / spec['representation']['inventory'])
    regional = regional_view(pd.read_parquet(export / 'gold_video_region_dataset.parquet'), catalog.gold_column.tolist())
    rows = _population(manifest, plan, status, config)
    table = arm_tables(regional, catalog, rows.index.tolist())[config['arm']].dropna(how='all')
    train_rows = rows.loc[table.index]
    y = train_rows.label.eq('Fake').to_numpy()
    members, oofs, summary = [], {}, {}
    for name in config['members']:
        if name == 'ridge':
            scorer = Ridge.fit(table, train_rows.label.eq('Fake'), *settings)
            oof, cfg = oof_scores(table, train_rows, settings, seed, folds), {}
        else:
            fit = select_and_fit(name, table, train_rows, settings, seed, folds)
            scorer, oof, cfg = fit['fitted'], fit['oof'].reindex(train_rows.index), fit['config']
        platt = fit_platt(oof.to_numpy(), y)
        members.append(Member(name, scorer, platt, cfg))
        oofs[name] = pd.Series(platt.predict_proba(np.nan_to_num(oof.to_numpy())[:, None])[:, 1], index=train_rows.index)
        summary[name] = dict(config=cfg, oof_auroc=auroc(y, oof.to_numpy()))
        print(name, summary[name], flush=True)
    ensemble_oof = pd.DataFrame(oofs).mean(axis=1)
    card = dict(model_id=config['model_id'], arm=config['arm'], combine=config['combine'], members=summary,
                ensemble_oof_auroc_internal=auroc(y, ensemble_oof.to_numpy()),
                oof_note='AUROC interno (dobras por origem, mesmas familias no treino e no teste); NAO mede generalizacao entre geradores. '
                         'Para isso, ver a avaliacao da Emenda 4 (evaluate).',
                training=dict(videos=int(len(train_rows)), real=int((~y).sum()), fake=int(y.sum()),
                              generators=sorted(train_rows.loc[y, 'df26_generator_family'].unique().tolist()),
                              include_commercial=config['training']['include_commercial'],
                              exclude_reserved_origins=config['training']['exclude_reserved_origins']),
                decision_threshold=config['decision_threshold'],
                warnings=['Escore de demonstracao: sem limiar operacional validado (protocolo).',
                          'Emenda 3: metadados do arquivo (duracao, FPS) separam falsos abertos de reais; o modelo pode herdar esse atalho.',
                          'Nos geradores comerciais a generalizacao foi heterogenea (Grok e Kling perto do acaso).'],
                provenance=dict(git_head=_git('rev-parse', 'HEAD'), release=directory.name,
                                gold_sha256=sha256(export / 'gold_video_region_dataset.parquet'),
                                protocol_sha256=sha256(ROOT / 'methodology/protocol.json'),
                                inventory_sha256=sha256(ROOT / spec['representation']['inventory']),
                                config_sha256=sha256(CONFIG), script_sha256=sha256(ROOT / SCRIPT),
                                seed=seed, folds=folds))
    model = FinalEnsemble(members, table.columns.tolist(), config['decision_threshold'], card)
    out = ROOT / config['output_dir']
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / 'model.joblib')
    write_json(card, out / 'model_card.json')
    save_reference(table, train_rows, members[0].scorer, out)
    print(json.dumps(card, indent=1, default=str)[:1500])


def load_model(path=None):
    path = Path(path) if path else ROOT / load_config()['output_dir'] / 'model.joblib'
    model = joblib.load(path)
    reference = path.parent / 'ridge_reference.json'
    model.ridge_reference = pd.Series(json.loads(reference.read_text())) if reference.exists() else None
    return model


def encoding_report(video):
    """ffprobe summary plus a flag when the file matches the open-generator encoding (Emenda 3 shortcut)."""
    out = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                   'stream=width,height,avg_frame_rate,nb_frames:format=duration,bit_rate',
                                   '-of', 'json', str(video)], text=True)
    info = json.loads(out)
    stream, fmt = info['streams'][0], info['format']
    num, den = (stream['avg_frame_rate'].split('/') + ['1'])[:2]
    fps = float(num) / float(den or 1)
    duration, bitrate = float(fmt['duration']), float(fmt.get('bit_rate') or 0)
    bpp = bitrate / (int(stream['width']) * int(stream['height']) * fps) if fps else None
    flag = any(abs(duration - d) < .006 for d in OPEN_GENERATOR_DURATIONS) and (bpp or 1) < .07
    return dict(fps=round(fps, 3), duration_s=round(duration, 3), bits_per_pixel=None if bpp is None else round(bpp, 4),
                matches_open_generator_encoding=bool(flag))


def extract_table(video, spec=None, arm='combined'):
    """Run the frozen extraction on one video and return its one-row feature table."""
    from src.data_engineering.method import _materialize
    spec = spec or load_protocol()
    video = Path(video).resolve()
    catalog = pd.read_csv(ROOT / spec['representation']['inventory'])
    with tempfile.TemporaryDirectory(dir=ROOT / 'data') as tmp:
        tmp = Path(tmp)
        row = pd.DataFrame([dict(video_id='upload', storage_path=str(video), filename=video.name, label='Unknown',
                                 sha256=sha256(video), df26_scenario='upload', df26_clip_id='upload')])
        manifest = tmp / 'manifest.csv'
        write_dataframe_atomic(row, manifest)
        _materialize(row.set_index('video_id', drop=False), manifest, tmp / 'out', spec, training_export=False)
        gold = pd.read_parquet(tmp / 'out/gold/gold_video_region_dataset.parquet')
    regional = regional_view(gold, catalog.gold_column.tolist())
    return arm_tables(regional, catalog, ['upload'])[arm]


def predict(video, model=None):
    model = model or load_model()
    result = model.score(extract_table(video)).iloc[0].to_dict()
    return dict(ensemble_probability_fake=result['ensemble'], label=result['label'],
                members={m.name: result[m.name] for m in model.members}, encoding=encoding_report(video),
                warnings=model.card['warnings'])


def evaluate():
    """Avaliacao pos-hoc do ensemble nos 7 folds do protocolo (generalizacao entre geradores)."""
    from methodology.encoding_calibration import _train_key, _score_model
    dirty = _git('status', '--porcelain', '--', AMENDMENT, SCRIPT, 'methodology/final_model.yaml')
    if dirty or not _git('log', '-1', '--format=%H', '--', AMENDMENT):
        raise ValueError(f'Commit the amendment, script and config before running:\n{dirty}')
    spec, config = load_protocol(), load_config()
    seed, folds = spec['evaluation']['seed'], spec['evaluation']['inner_folds']
    pre = spec['preprocessing']
    settings = (pre['min_coverage'], pre['clip'], spec['estimator']['penalty'])
    directory = release_directory()
    published = directory / 'final_model_eval'
    if published.exists():
        raise FileExistsError('Ensemble evaluation already published for this release')
    export = directory / 'export'
    status = pd.read_csv(export / 'coverage.csv').set_index('video_id').status
    manifest = pd.read_csv(MANIFEST)
    plan = contract(manifest)
    catalog = pd.read_csv(ROOT / spec['representation']['inventory'])
    regional = regional_view(pd.read_parquet(export / 'gold_video_region_dataset.parquet'), catalog.gold_column.tolist())
    ids = plan.loc[plan.partition.ne('excluded'), 'video_id'].unique()
    table = arm_tables(regional, catalog, ids)[config['arm']]
    memory, rows = {}, []
    for family, fold in plan.groupby('family'):
        train = fold[fold.partition.eq('train')].set_index('video_id')
        train = train.loc[~status.loc[train.index].eq('failed')]
        test = fold[fold.partition.eq('inference')].set_index('video_id')
        scored = test.index[~status.loc[test.index].eq('failed')]
        y = train.label.eq('Fake').to_numpy()
        frame = test[['source_key', 'label']].assign(family=family)
        probs = {}
        for name in config['members']:
            test_scores, oof, _ = _score_model(name, table, train, test.index, scored, settings, seed, folds, memory,
                                               _train_key(train))
            platt = fit_platt(oof.reindex(train.index).to_numpy(), y)
            p = pd.Series(np.nan, index=test.index)
            ok = test_scores.notna()
            p.loc[ok] = platt.predict_proba(test_scores[ok].to_numpy()[:, None])[:, 1]
            probs[name] = p
            frame[name] = p.to_numpy()
        frame['ensemble'] = pd.DataFrame(probs).mean(axis=1, skipna=True).to_numpy()
        rows.append(frame.reset_index())
        print(family, {n: round(auroc(frame.label.eq('Fake').to_numpy(), frame[n].to_numpy()), 3)
                       for n in [*config['members'], 'ensemble']}, flush=True)
    scores = pd.concat(rows, ignore_index=True)
    metrics = []
    for family, part in scores.groupby('family'):
        yy = part.label.eq('Fake').to_numpy()
        for name in [*config['members'], 'ensemble']:
            p = part[name].to_numpy()
            ok = np.isfinite(p)
            metrics.append(dict(family=family, model=name, auroc=auroc(yy, p), tpr_at_0_5=float((p[ok & yy] >= .5).mean()),
                                tnr_at_0_5=float((p[ok & ~yy] < .5).mean()), brier=float(np.mean((p[ok] - yy[ok]) ** 2)),
                                n_real=int((~yy).sum()), n_fake=int(yy.sum())))
    metrics = pd.DataFrame(metrics)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp) / 'final_model_eval'
        write_dataframe_atomic(scores, stage / 'scores_per_video.csv')
        write_dataframe_atomic(metrics, stage / 'metrics.csv')
        write_json(dict(head=_git('rev-parse', 'HEAD'), amendment_sha256=sha256(ROOT / AMENDMENT),
                        script_sha256=sha256(ROOT / SCRIPT), config_sha256=sha256(CONFIG)), stage / 'provenance.json')
        stage.rename(published)


if __name__ == '__main__':
    # Re-import so pickled classes live in 'methodology.final_model', not '__main__' (needed by the server).
    import methodology.final_model as module
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['train', 'evaluate', 'predict', 'reference'])
    parser.add_argument('video', nargs='?')
    args = parser.parse_args()
    if args.action == 'train':
        module.train()
    elif args.action == 'evaluate':
        module.evaluate()
    elif args.action == 'reference':
        module.reference()
    else:
        print(json.dumps(module.predict(args.video), indent=2, default=str))
