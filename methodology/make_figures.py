"""Figures and tables for slides and article, generated only from versioned run artifacts.

Default output: docs/figuras_resultados/ (figures as PNG+PDF, tables as CSV/Markdown/LaTeX,
README.md with what each item shows, how to read it and its limits, manifest.json with hashes).
Nothing here trains a model or changes a result. The only computation beyond reading
`results/` and `secondary_metrics/` is (i) per-family paired bootstrap of the primary
contrast, checked against `open_endpoint.json`, and (ii) descriptor time series and
derivatives of example videos, checked against the Gold columns.

Usage: .venv/bin/python -m methodology.make_figures [--release DIR] [--output DIR] [--only F5,V1]
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from eda.df26_eda import _weighted_auc  # noqa: E402
from methodology.secondary_metrics import roc_points  # noqa: E402
from src.research.protocol import ROOT, load_protocol, sha256  # noqa: E402
from src.research.temporal_endpoint import FAMILIES  # noqa: E402

from src.data_engineering.cohort_contract import contract  # noqa: E402

BASE = ROOT / 'data/df26/release_candidate'
MANIFEST = ROOT / 'data/bronze/manifests/bronze_manifest_df26.csv'
OUT = ROOT / 'docs/figuras_resultados'
COMMERCIAL = ('Grok_Imagine', 'Kling_3.0', 'Veo_3.1', 'Wan_2.6')
FOLDS = (*FAMILIES, *COMMERCIAL)
NAME = {'HunyuanVideo_1.5': 'HunyuanVideo 1.5', 'LTX_2.3': 'LTX 2.3', 'Wan_2.2': 'Wan 2.2', 'Grok_Imagine': 'Grok Imagine',
        'Kling_3.0': 'Kling 3.0', 'Veo_3.1': 'Veo 3.1', 'Wan_2.6': 'Wan 2.6'}
ARM_LABEL = {'spatial': 'Espacial', 'combined': 'Espacial + temporal', 'Q_availability': 'Controle Q (disponibilidade)'}
C = dict(spatial='#0072B2', combined='#D55E00', Q_availability='#7F7F7F', Real='#009E73', Fake='#CC79A7',
         train='#56B4E9', test='#E69F00', ink='#222222', grid='#D9D9D9')
SEED_EXAMPLE = 'figure-example-v1:'
DESCRIPTORS = [('photo_face_l_mean', 'Luminosidade L (Lab) do rosto'), ('lap_face_abs_mean', 'Laplaciano: média de |L| no rosto')]

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#666666', 'figure.dpi': 110,
                     'axes.grid': True, 'grid.color': C['grid'], 'grid.linewidth': .5, 'axes.axisbelow': True})

CAPTIONS = {}


def register(key, title, shows, read, limit):
    CAPTIONS[key] = dict(title=title, shows=shows, read=read, limit=limit)


# ------------------------------------------------------------------ io helpers

def find_release():
    candidates = [d for d in BASE.iterdir() if d.is_dir() and not d.is_symlink() and (d / 'results').exists()]
    if len(candidates) != 1:
        raise ValueError(f'Expected one release directory with results, found {len(candidates)}')
    return candidates[0]


class Data:
    def __init__(self, release):
        self.release = Path(release)
        self.pred = pd.read_csv(self.release / 'results/predictions.csv')
        self.endpoint = json.loads((self.release / 'results/open_endpoint.json').read_text())
        sec = self.release / 'secondary_metrics'
        self.metrics = pd.read_csv(sec / 'metrics.csv')
        self.deltas = pd.read_csv(sec / 'arm_deltas.csv')
        self.confusion = pd.read_csv(sec / 'confusion.csv')
        self.thresholds = pd.read_csv(sec / 'thresholds.csv')
        self.coverage = pd.read_csv(self.release / 'export/coverage.csv')
        self.plan = pd.read_parquet(BASE / 'plan/folds.parquet')
        self.counts = pd.read_csv(BASE / 'plan/counts.csv')
        self.manifest = pd.read_csv(MANIFEST).set_index('video_id', drop=False)
        self.spec = load_protocol()
        self._gold = None

    @property
    def gold(self):
        if self._gold is None:
            self._gold = pd.read_parquet(self.release / 'export/gold_video_region_dataset.parquet')
        return self._gold

    def threshold(self, arm, family, rule='youden'):
        row = self.thresholds[(self.thresholds.arm == arm) & (self.thresholds.family == family) & (self.thresholds.rule == rule)]
        return float(row.threshold.iloc[0])

    def metric(self, arm, family, column, rule='youden'):
        group = 'open' if family in FAMILIES else 'commercial'
        row = self.metrics[(self.metrics.arm == arm) & (self.metrics.group == group) & (self.metrics.family == family)
                           & (self.metrics.rule == rule)]
        return row.iloc[0]


def save_fig(fig, name, output):
    (output / 'figuras').mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(output / 'figuras' / f'{name}.{ext}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def md_table(df):
    cells = [[str(c) for c in df.columns]] + [[str(v) for v in row] for row in df.itertuples(index=False)]
    lines = ['| ' + ' | '.join(cells[0]) + ' |', '|' + '|'.join('---' for _ in cells[0]) + '|']
    lines += ['| ' + ' | '.join(r) + ' |' for r in cells[1:]]
    return '\n'.join(lines)


def latex_table(df, caption, label):
    def esc(text):
        return str(text).replace('\\', r'\textbackslash{}').replace('&', r'\&').replace('%', r'\%').replace('_', r'\_').replace('#', r'\#')
    spec = 'l' + 'r' * (len(df.columns) - 1)
    rows = [' & '.join(esc(v) for v in row) + r' \\' for row in df.itertuples(index=False)]
    return '\n'.join([r'\begin{table}[ht]', r'  \centering', f'  \\caption{{{esc(caption)}}}', f'  \\label{{{label}}}',
                      f'  \\begin{{tabular}}{{{spec}}}', r'    \toprule', '    ' + ' & '.join(esc(c) for c in df.columns) + r' \\',
                      r'    \midrule', *('    ' + r for r in rows), r'    \bottomrule', r'  \end{tabular}', r'\end{table}', ''])


def save_table(df, key, caption, output, read=''):
    directory = output / 'tabelas'
    directory.mkdir(parents=True, exist_ok=True)
    df.to_csv(directory / f'{key}.csv', index=False)
    (directory / f'{key}.md').write_text(f'**{caption}**\n\n{md_table(df)}\n')
    (directory / f'{key}.tex').write_text(latex_table(df, caption, f'tab:{key.lower()}'))
    CAPTIONS[key] = dict(title=caption, shows='Tabela (CSV, Markdown e LaTeX).', read=read, limit='')


def f3(x):
    return f'{x:.3f}'.replace('.', ',')


def ci(row, col):
    return f'{f3(row[col])} [{f3(row[col + "_lo"])}; {f3(row[col + "_hi"])}]'


# ------------------------------------------------------------------ statistics reused by figures

def per_family_deltas(pred, repeats=1000, seed=26):
    """Paired origin bootstrap of the primary contrast, per family, with the same draws as `open_endpoint.json`."""
    rows = pred[pred.family.isin(FAMILIES)].copy()
    sources, rows['idx'] = np.unique(rows.source_key, return_inverse=True)
    groups = {}
    for family in FAMILIES:
        fold = rows[rows.family == family]
        groups[family] = (fold.label.eq('Fake').to_numpy(), fold[['spatial', 'combined']].to_numpy(float), fold.idx.to_numpy())

    def compute(weights):
        out = []
        for family in FAMILIES:
            y, s, idx = groups[family]
            w = weights[idx].astype(float)
            a, b = (_weighted_auc(y, s[:, i], w) for i in range(2))
            out.append((a, b, b - a))
        return np.array(out)

    point = compute(np.ones(len(sources)))
    rng = np.random.default_rng(seed)
    draws = np.array([compute(np.bincount(rng.integers(len(sources), size=len(sources)), minlength=len(sources)))
                      for _ in range(repeats)])
    macro = draws[:, :, 2].mean(axis=1)
    return point, np.quantile(draws[:, :, 2], [.025, .975], axis=0).T, float(point[:, 2].mean()), np.quantile(macro, [.025, .975])


# ------------------------------------------------------------------ figures

register('F2', 'Desenho do protocolo (contrato por fold)',
         'Quem treina e quem é pontuado em cada um dos 7 folds; os 57 reais reservados são os mesmos em todos.',
         'Azul = ajusta o modelo; laranja = só recebe escore; cinza = excluído. Em fold aberto o treino tem os falsos das outras duas famílias abertas; em fold comercial, de todas as três.',
         'Não são 7 testes independentes: os reais reservados se repetem.')


def fig_protocol(d, out):
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, len(FOLDS) + 0.9)
    ax.axis('off')
    ax.grid(False)
    heads = ['Treino: reais\n(desenvolvimento)', 'Treino: falsos\nabertos', 'Teste: reais\nreservados', 'Teste: falsos reservados\nda família avaliada', 'Não usado']
    xs = [1, 24, 47, 66, 88]
    ws = [21, 21, 17, 20, 11]
    for x, w, h in zip(xs, ws, heads):
        ax.text(x + w / 2, len(FOLDS) + .35, h, ha='center', va='bottom', fontsize=8.5, weight='bold')
    cnt = d.counts.set_index(['family', 'partition', 'label']).videos
    for i, fam in enumerate(FOLDS):
        y = len(FOLDS) - 1 - i
        n = [cnt[(fam, 'train', 'Real')], cnt[(fam, 'train', 'Fake')], cnt[(fam, 'inference', 'Real')],
             cnt[(fam, 'inference', 'Fake')], cnt[(fam, 'excluded', 'Fake')] if (fam, 'excluded', 'Fake') in cnt.index else 0]
        cols = [C['train'], C['train'], C['test'], C['test'], '#CCCCCC']
        for x, w, k, color in zip(xs, ws, n, cols):
            ax.add_patch(Rectangle((x, y - .36), w, .72, color=color, alpha=.85, lw=0))
            ax.text(x + w / 2, y, f'{k:,}'.replace(',', '.'), ha='center', va='center', fontsize=8.5)
        ax.text(0, y, NAME[fam] + (' (comercial)' if fam in COMMERCIAL else ''), ha='right', va='center', fontsize=8.5)
    ax.set_title('Cada linha é um fold: a família avaliada nunca entra no treino; origens de treino e de teste são disjuntas', fontsize=10)
    save_fig(fig, 'F2_protocolo', out)


register('F5', 'AUROC por fold e braço, com IC 95% por origem',
         'AUROC do braço espacial, do espacial + temporal e do controle Q em cada família avaliada, nos reais e falsos reservados.',
         'Linha tracejada em 0,5 = acaso. Barras = IC percentil 95% (1.000 reamostragens de origens), condicional aos modelos ajustados.',
         'Os 57 reais se repetem em todos os folds; as famílias comerciais são avaliação secundária e descritiva.')


def fig_auroc(d, out):
    fig, ax = plt.subplots(figsize=(11, 4.4))
    arms = ['spatial', 'combined', 'Q_availability']
    offset = {'spatial': -.22, 'combined': 0, 'Q_availability': .22}
    for j, fam in enumerate(FOLDS):
        for arm in arms:
            r = d.metric(arm, fam, 'auroc')
            ax.errorbar(j + offset[arm], r.auroc, yerr=[[r.auroc - r.auroc_lo], [r.auroc_hi - r.auroc]], fmt='o', color=C[arm],
                        capsize=3, ms=5, label=ARM_LABEL[arm] if j == 0 else None)
    ax.axhline(.5, color='#777777', ls='--', lw=1)
    ax.axvline(2.5, color='#BBBBBB', lw=1)
    ax.text(1, 1.03, 'Famílias abertas (resultado principal)', ha='center', fontsize=9, weight='bold')
    ax.text(4.5, 1.03, 'Geradores comerciais (secundário)', ha='center', fontsize=9, weight='bold')
    ax.set_xticks(range(len(FOLDS)), [NAME[f] for f in FOLDS])
    ax.set_ylim(.3, 1.08)
    ax.set_ylabel('AUROC (Fake = positivo)')
    ax.legend(loc='lower left', frameon=False, ncol=3)
    save_fig(fig, 'F5_auroc_por_fold', out)


register('F6', 'Contraste primário: ΔAUROC (espacial + temporal) − espacial',
         'Diferença de AUROC nos mesmos vídeos, por família aberta, e a média das três (endpoint confirmatório).',
         'À direita de zero favorece os derivados temporais. O IC da média (−0,043 a +0,055) contém zero: resultado inconclusivo, não prova de ausência de efeito.',
         'IC por família é descritivo (mesmas reamostragens do primário); o confirmatório é só a média.')


def fig_forest(d, out):
    point, per_ci, macro, macro_ci = per_family_deltas(d.pred)
    expected = d.endpoint['percentile_95']
    if not (np.allclose(macro_ci, expected, atol=1e-12) and abs(macro - d.endpoint['macro_delta']) < 1e-12):
        raise ValueError('Recomputed primary contrast differs from open_endpoint.json')
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    labels = [NAME[f] for f in FAMILIES] + ['Média das três (primário)']
    vals = [*point[:, 2], macro]
    lows = [*per_ci[:, 0], macro_ci[0]]
    highs = [*per_ci[:, 1], macro_ci[1]]
    for i, (v, lo, hi) in enumerate(zip(vals, lows, highs)):
        main = i == len(vals) - 1
        ax.plot([lo, hi], [i, i], color=C['combined'] if main else '#555555', lw=3 if main else 2)
        ax.plot(v, i, 'D' if main else 'o', color=C['ink'], ms=7 if main else 6)
        ax.text(max(highs) + .012, i, f'{v:+.3f} [{lo:+.3f}; {hi:+.3f}]'.replace('.', ','), va='center', fontsize=8.5)
    ax.axvline(0, color='#777777', ls='--')
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel('ΔAUROC = AUROC(espacial + temporal) − AUROC(espacial); IC 95% pareado por origem')
    ax.set_xlim(min(lows) - .03, max(highs) + .13)
    ax.grid(axis='y', visible=False)
    save_fig(fig, 'F6_contraste_primario', out)
    return dict(point=point, per_ci=per_ci, macro=macro, macro_ci=macro_ci)


register('F7', 'Curvas ROC por fold e ponto operacional',
         'ROC dos braços espacial e espacial + temporal em cada fold; o marcador mostra o ponto obtido com o limiar T-Youden definido no treino.',
         'Mais perto do canto superior esquerdo é melhor. A área sombreada (FPR ≤ 0,10) é a que o pAUC resume. O marcador fora da curva ideal mostra o custo de transferir o limiar.',
         'Resolução em FPR de 1/57; o limiar vem do treino e não é "operacional".')


def fig_roc(d, out):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), sharex=True, sharey=True)
    for ax, fam in zip(axes.flat, FOLDS):
        fold = d.pred[d.pred.family == fam]
        y = fold.label.eq('Fake').to_numpy()
        ax.axvspan(0, .1, color='#EEEEEE')
        ax.plot([0, 1], [0, 1], color='#999999', ls=':', lw=1)
        for arm in ('spatial', 'combined'):
            s = fold[arm].to_numpy(float)
            fpr, tpr, _, _ = roc_points(y, s, np.ones(len(y)))
            ax.step(fpr, tpr, where='post', color=C[arm], lw=1.6, label=ARM_LABEL[arm])
            t = d.threshold(arm, fam)
            ax.plot((s[~y] >= t).mean(), (s[y] >= t).mean(), 'o', color=C[arm], mec='white', ms=7)
        r = d.metric('combined', fam, 'auroc')
        ax.set_title(f'{NAME[fam]}  (AUROC {f3(d.metric("spatial", fam, "auroc").auroc)} / {f3(r.auroc)})', fontsize=9)
        ax.set_aspect('equal')
    axes.flat[7].axis('off')
    axes.flat[7].text(0, .55, 'Sombreado: FPR ≤ 0,10\nMarcador: limiar T-Youden do treino\nAUROC: espacial / espacial + temporal', fontsize=9)
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[7].legend(h, l, loc='lower left', frameon=False)
    for ax in axes[1]:
        ax.set_xlabel('FPR')
    for ax in axes[:, 0]:
        ax.set_ylabel('TPR')
    save_fig(fig, 'F7_curvas_roc', out)


register('F8', 'Matrizes de confusão por fold',
         'Contagens VP/FP/VN/FN com o limiar T-Youden do treino, para os braços espacial e espacial + temporal.',
         'Linhas = classe verdadeira; colunas = decisão. Percentuais por linha (TNR e TPR na diagonal).',
         'Não somar entre folds: os mesmos 57 reais aparecem em todos.')


def fig_confusion(d, out):
    fig, axes = plt.subplots(2, 7, figsize=(15.5, 5.2))
    for r, arm in enumerate(('spatial', 'combined')):
        for c, fam in enumerate(FOLDS):
            row = d.confusion[(d.confusion.arm == arm) & (d.confusion.family == fam) & (d.confusion.rule == 'youden')].iloc[0]
            m = np.array([[row.tn, row.fp], [row.fn, row.tp]], float)
            pct = m / m.sum(axis=1, keepdims=True)
            ax = axes[r, c]
            ax.imshow(pct, cmap='Blues', vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f'{int(m[i, j])}\n{pct[i, j] * 100:.0f}%', ha='center', va='center', color='white' if pct[i, j] > .55 else C['ink'], fontsize=9)
            ax.set_xticks([0, 1], ['Real', 'Falso'])
            ax.set_yticks([0, 1], ['Real', 'Falso'])
            ax.grid(False)
            ax.set_title(NAME[fam] if r == 0 else '', fontsize=9)
            if c == 0:
                ax.set_ylabel(ARM_LABEL[arm] + '\nclasse verdadeira')
            if r == 1:
                ax.set_xlabel('decisão')
    save_fig(fig, 'F8_matrizes_confusao', out)


register('F9', 'Deslocamento de limiar: TPR e TNR por fold',
         'Taxa de acerto de falsos (TPR) e de reais (TNR) com o limiar fixado no treino, por fold; losango = AUROC do mesmo fold.',
         'TNR cai pouco, mas o TPR cai muito nos comerciais: o limiar das famílias abertas não se transfere. A AUROC sozinha não mostra isso.',
         'Queda de TPR mede deslocamento de domínio, não erro do classificador.')


def fig_shift(d, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, arm in zip(axes, ('spatial', 'combined')):
        x = np.arange(len(FOLDS))
        tpr = [d.metric(arm, f, 'tpr').tpr for f in FOLDS]
        tnr = [d.metric(arm, f, 'tnr').tnr for f in FOLDS]
        auc = [d.metric(arm, f, 'auroc').auroc for f in FOLDS]
        ax.bar(x - .2, tpr, .38, color=C['Fake'], label='TPR (falsos detectados)')
        ax.bar(x + .2, tnr, .38, color=C['Real'], label='TNR (reais preservados)')
        ax.plot(x, auc, 'D', color=C['ink'], ms=6, label='AUROC')
        ax.axvline(2.5, color='#BBBBBB')
        ax.set_xticks(x, [NAME[f] for f in FOLDS], rotation=25, ha='right')
        ax.set_ylim(0, 1.05)
        ax.set_title(ARM_LABEL[arm])
    axes[0].set_ylabel('Taxa / AUROC')
    axes[0].legend(frameon=False, loc='upper right', fontsize=8)
    save_fig(fig, 'F9_deslocamento_limiar', out)


register('F10', 'Controle de disponibilidade (Q) frente aos braços principais',
         'AUROC do controle Q (só frações de descritores finitos por região) ao lado do espacial e do espacial + temporal.',
         'Q acima de 0,5 indica algum atalho de disponibilidade/qualidade de extração; os braços principais ficam acima de Q nos folds abertos.',
         'Q não mede síntese; não explica sozinho o desempenho.')


def fig_q(d, out):
    fig, ax = plt.subplots(figsize=(10, 4))
    w = .26
    for k, arm in enumerate(('spatial', 'combined', 'Q_availability')):
        v = [d.metric(arm, f, 'auroc').auroc for f in FOLDS]
        ax.bar(np.arange(len(FOLDS)) + (k - 1) * w, v, w, color=C[arm], label=ARM_LABEL[arm])
    ax.axhline(.5, color='#777777', ls='--')
    ax.axvline(2.5, color='#BBBBBB')
    ax.set_xticks(range(len(FOLDS)), [NAME[f] for f in FOLDS], rotation=15)
    ax.set_ylim(.4, 1)
    ax.set_ylabel('AUROC')
    ax.legend(frameon=False, ncol=3, loc='upper right')
    save_fig(fig, 'F10_controle_q', out)


register('F11', 'Cobertura da extração por região e grupo',
         'Percentual de vídeos com cada tipo regional detectado, por grupo (real/falso, desenvolvimento/reservado).',
         'Cobertura de região não equivale a qualidade da região. Os 4 vídeos sem rosto (uma origem reservada) foram pontuados com as demais regiões.',
         'Revisão humana de regiões foi parcial (150/186 quadros).')


def fig_coverage(d, out):
    plan = d.plan[d.plan.partition != 'excluded']
    reserved = set(plan.loc[plan.partition == 'inference', 'video_id'])
    videos = plan.drop_duplicates('video_id')[['video_id', 'label', 'df26_generator_family']].copy()
    videos['group'] = np.where(videos.video_id.isin(reserved), 'reservado', 'desenvolvimento')
    commercial = videos.df26_generator_family.isin(COMMERCIAL)
    videos['kind'] = np.where(videos.label == 'Real', 'Real', np.where(commercial, 'Falso comercial', 'Falso aberto'))
    videos['grp'] = videos.kind + ' · ' + videos.group
    present = d.gold.groupby(['video_id', 'region_type']).size().unstack(fill_value=0).gt(0)
    regions = ['rosto_completo', 'olhos', 'boca', 'corpo', 'fundo']
    present = present.reindex(columns=regions, fill_value=False)
    table = videos.set_index('video_id').join(present).fillna(False)
    summary = table.groupby('grp')[regions].mean() * 100
    n = table.groupby('grp').size()
    order = [g for g in ['Real · desenvolvimento', 'Real · reservado', 'Falso aberto · desenvolvimento', 'Falso aberto · reservado',
                         'Falso comercial · reservado'] if g in summary.index]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    img = ax.imshow(summary.loc[order].to_numpy(), cmap='Blues', vmin=90, vmax=100, aspect='auto')
    for i, g in enumerate(order):
        for j, r in enumerate(regions):
            v = summary.loc[g, r]
            ax.text(j, i, f'{v:.1f}%'.replace('.', ','), ha='center', va='center', color='white' if v > 97 else C['ink'])
    ax.set_xticks(range(len(regions)), ['Rosto', 'Olhos', 'Boca', 'Corpo', 'Fundo'])
    ax.set_yticks(range(len(order)), [f'{g} (n={n[g]})' for g in order])
    ax.grid(False)
    fig.colorbar(img, ax=ax, label='% de vídeos com a região (escala 90–100%)')
    save_fig(fig, 'F11_cobertura_regional', out)
    return summary.loc[order].round(2).reset_index().assign(n=[n[g] for g in order]).rename(columns={'grp': 'grupo'})


register('F12', 'Distribuição dos escores por classe e limiar',
         'Histogramas dos escores de reais e falsos reservados em cada fold, com o limiar T-Youden do treino (braço espacial + temporal).',
         'Quanto menor a sobreposição, maior a AUROC. A linha vertical é o limiar; escores do Ridge não são probabilidades e podem sair de [0, 1].',
         'Os mesmos 57 reais aparecem em todos os histogramas.')


def fig_hist(d, out):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True)
    bins = np.linspace(d.pred.combined.min() - .02, d.pred.combined.max() + .02, 26)
    for ax, fam in zip(axes.flat, FOLDS):
        fold = d.pred[d.pred.family == fam]
        for label in ('Real', 'Fake'):
            ax.hist(fold.loc[fold.label == label, 'combined'], bins=bins, color=C[label], alpha=.6, label='Real' if label == 'Real' else 'Falso', density=True)
        ax.axvline(d.threshold('combined', fam), color=C['ink'], ls='--', lw=1.2)
        ax.set_title(NAME[fam], fontsize=9)
    axes.flat[7].axis('off')
    h, l = axes.flat[0].get_legend_handles_labels()
    axes.flat[7].legend(h + [plt.Line2D([], [], color=C['ink'], ls='--')], l + ['Limiar T-Youden (treino)'], loc='center', frameon=False)
    for ax in axes[1]:
        ax.set_xlabel('Escore (espacial + temporal)')
    save_fig(fig, 'F12_distribuicao_escores', out)


register('F13', 'Validação interna (desenvolvimento) × teste externo',
         'ΔAUROC por família: na validação interna (B3 − B1, exploratória) e no teste reservado (espacial + temporal − espacial).',
         'O ganho temporal visto internamente (+0,04 a +0,06) não se reproduz no teste externo, onde o IC cobre zero.',
         'Protocolos e representações diferentes; a validação interna é de desenvolvimento e não pode ser resultado principal.')


def fig_internal(d, out, forest):
    comp = pd.read_csv(ROOT / 'data/reports/df26_robust_v1/comparison.csv')
    b3 = comp[comp.representation == 'B3'].set_index('outer_family')
    fig, ax = plt.subplots(figsize=(8.8, 4))
    for i, fam in enumerate(FAMILIES):
        r = b3.loc[fam]
        ax.plot([r.delta_ci_low, r.delta_ci_high], [i - .17, i - .17], color='#555555', lw=2.2)
        ax.plot(r.delta_vs_B1, i - .17, 'o', color='#555555', label='Validação interna (desenvolvimento, B3 − B1)' if i == 0 else None)
        lo, hi = forest['per_ci'][i]
        ax.plot([lo, hi], [i + .17, i + .17], color=C['combined'], lw=2.2)
        ax.plot(forest['point'][i, 2], i + .17, 's', color=C['combined'], label='Teste reservado (combinado − espacial)' if i == 0 else None)
    ax.axvline(0, color='#777777', ls='--')
    ax.set_yticks(range(len(FAMILIES)), [NAME[f] for f in FAMILIES])
    ax.invert_yaxis()
    ax.set_xlabel('ΔAUROC com IC 95% por origem')
    ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.18), ncol=2)
    ax.grid(axis='y', visible=False)
    save_fig(fig, 'F13_interno_vs_externo', out)


# ------------------------------------------------------------------ video examples

def read_frame(path, index):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f'Cannot decode frame {index} of {path}')
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


class VideoTables:
    def __init__(self, d):
        self.d = d
        self.shard = d.coverage.set_index('video_id').shard

    def frame_features(self, vid):
        return pd.read_parquet(Path(self.shard[vid]) / 'silver/frame_features' / f'{vid}.parquet')

    def metadata(self, vid):
        return pd.read_parquet(Path(self.shard[vid]) / 'silver/face_metadata' / f'{vid}.parquet')

    def face_series(self, vid, column):
        f = self.frame_features(vid)
        f = f[f.region_type == 'rosto_completo']
        track = f.track_id.value_counts().index[0]
        f = f[f.track_id == track].sort_values('frame_id')
        return track, f[['frame_id', 'timestamp_s', column]].dropna().reset_index(drop=True)


def derivatives(t, x):
    t, x = np.asarray(t, float), np.asarray(x, float)
    d1 = np.diff(x) / np.diff(t)
    tm = (t[1:] + t[:-1]) / 2
    d2 = np.diff(d1) / np.diff(tm)
    return tm, d1, d2


def draw_boxes(ax, meta, frame_id):
    rows = meta[meta.frame_id == frame_id]
    colors = {'rosto_completo': '#00FF00', 'olhos': '#FFD400', 'boca': '#FF4D4D'}
    for r in rows.itertuples():
        if r.region_type in colors:
            ax.add_patch(Rectangle((r.bbox_x1, r.bbox_y1), r.bbox_x2 - r.bbox_x1, r.bbox_y2 - r.bbox_y1, fill=False,
                                   ec=colors[r.region_type], lw=1.4))


def choose_example(d, tables, family):
    """Deterministic, score-blind choice: lowest hash of the origin among reserved pairs with a face in both videos."""
    fold = d.pred[d.pred.family == family]
    real = fold[fold.label == 'Real'].set_index('source_key')
    fake = fold[fold.label == 'Fake'].sort_values('video_id').drop_duplicates('source_key').set_index('source_key')
    both = sorted(set(real.index) & set(fake.index), key=lambda k: hashlib.sha256((SEED_EXAMPLE + k).encode()).hexdigest())
    for key in both:
        ok = True
        for vid in (real.loc[key, 'video_id'], fake.loc[key, 'video_id']):
            try:
                if len(tables.face_series(vid, DESCRIPTORS[0][0])[1]) < 8:
                    ok = False
            except Exception:
                ok = False
        if ok:
            return key, real.loc[key], fake.loc[key]
    raise ValueError(f'No example pair for {family}')


register('V1', 'Par real × falso com as métricas do método (um por família aberta)',
         'Quadros amostrados do vídeo real e do falso da mesma origem reservada, com rosto/olhos/boca; série temporal de dois descritores, a mediana espacial, as derivadas |d1| e sua mediana (resumo temporal) e os escores finais com o limiar.',
         'Mediana espacial = resumo do braço espacial. Mediana de |d1| = resumo temporal (variação do descritor por segundo, não velocidade física). Os escores são do Ridge treinado sem a família; acima do limiar = decisão "falso".',
         'O par é escolhido por regra cega ao resultado (menor hash SHA-256 da origem entre os reservados com rosto), não por desempenho: pode mostrar erro. Exemplo ilustrativo, não prova de causalidade.')


def fig_pair(d, tables, family, out):
    key, real, fake = choose_example(d, tables, family)
    fig = plt.figure(figsize=(14, 9.6))
    gs = GridSpec(4, 8, figure=fig, height_ratios=[.8, 1, 1, .8], hspace=.5, wspace=.55)
    side = {}
    for col0, row, tag in ((0, real, 'Real'), (4, fake, 'Falso')):
        vid = row.video_id
        meta = tables.metadata(vid)
        track, series = tables.face_series(vid, DESCRIPTORS[0][0])
        ids = series.frame_id.to_numpy()
        pick = ids[np.linspace(0, len(ids) - 1, 4).round().astype(int)]
        path = ROOT / d.manifest.loc[vid, 'storage_path']
        for k, fid in enumerate(pick):
            ax = fig.add_subplot(gs[0, col0 + k])
            ax.imshow(read_frame(path, fid))
            draw_boxes(ax, meta[meta.track_id.isin([track, 'face_1', 'global']) | True], fid)
            t = series.loc[series.frame_id == fid, 'timestamp_s'].iloc[0]
            ax.set_title(f'{tag}  t = {t:.1f} s' if k == 0 else f't = {t:.1f} s', fontsize=9, color=C['Real'] if tag == 'Real' else C['Fake'], weight='bold')
            ax.axis('off')
        side[tag] = (vid, track)
    for r, (col, label) in enumerate(DESCRIPTORS):
        ax_s = fig.add_subplot(gs[r + 1, 0:4])
        ax_d = fig.add_subplot(gs[r + 1, 4:8])
        notes_s, notes_d = [], []
        for tag in ('Real', 'Falso'):
            vid, track = side[tag]
            _, ser = tables.face_series(vid, col)
            t, x = ser.timestamp_s.to_numpy(), ser[col].to_numpy()
            color = C['Real'] if tag == 'Real' else C['Fake']
            tm, d1, d2 = derivatives(t, x)
            med, m1, m2 = np.median(x), np.median(np.abs(d1)), np.median(np.abs(d2))
            ax_s.plot(t, x, '-o', color=color, ms=3.5, lw=1.4, label=tag)
            ax_s.axhline(med, color=color, ls='--', lw=1)
            ax_d.vlines(tm, 0, np.abs(d1), color=color, lw=2.2, alpha=.8)
            ax_d.axhline(m1, color=color, ls='--', lw=1)
            notes_s.append(f'{tag}: mediana = {med:.2f}')
            notes_d.append(f'{tag}: mediana |d1| = {m1:.2f}  (|d2| = {m2:.1f})')
            gold = d.gold[(d.gold.video_id == vid) & (d.gold.region_type == 'rosto_completo') & (d.gold.track_id == track)]
            if len(gold):
                g1 = gold[f'temporal__{col}__d1_abs_median'].iloc[0]
                gs_med = gold[f'{col}_median'].iloc[0]
                if not (np.isclose(g1, m1, rtol=1e-6, atol=1e-9) and np.isclose(gs_med, med, rtol=1e-6, atol=1e-9)):
                    print(f'  aviso: {col} {tag} difere da Gold (mediana {med:.4f} vs {gs_med:.4f}; |d1| {m1:.4f} vs {g1:.4f})')
        ax_s.set_title(f'{label}: série por quadro e mediana espacial', fontsize=9)
        ax_s.set_xlabel('tempo (s)')
        ax_s.text(.01, .02, '\n'.join(notes_s), transform=ax_s.transAxes, fontsize=8.5, va='bottom', bbox=dict(fc='white', ec='#CCCCCC', alpha=.9))
        ax_s.legend(frameon=False, loc='upper right', fontsize=8)
        ax_d.set_title(f'{label}: |d1| entre amostras e mediana (resumo temporal)', fontsize=9)
        ax_d.set_xlabel('tempo (s)')
        ax_d.text(.01, .98, '\n'.join(notes_d), transform=ax_d.transAxes, fontsize=8.5, va='top', bbox=dict(fc='white', ec='#CCCCCC', alpha=.9))
    for k, arm in enumerate(('spatial', 'combined')):
        ax = fig.add_subplot(gs[3, k * 4:(k + 1) * 4])
        thr = d.threshold(arm, family)
        sr, sf = float(real[arm]), float(fake[arm])
        for yv, s, tag in ((1, sr, 'Real'), (0, sf, 'Falso')):
            ax.plot(s, yv, 'o', color=C['Real'] if tag == 'Real' else C['Fake'], ms=11)
            verdict = ('Falso' if s >= thr else 'Real')
            ok = verdict == tag
            ax.text(s, yv + .22, f'{tag}: escore {s:.2f} → decisão {verdict} ({"acerto" if ok else "erro"})', ha='center', fontsize=8.5,
                    color=C['ink'])
        ax.axvline(thr, color=C['ink'], ls='--')
        ax.text(thr, -.55, f'limiar T-Youden = {thr:.2f}', ha='center', fontsize=8)
        lo, hi = min(sr, sf, thr), max(sr, sf, thr)
        pad = max(hi - lo, .2) * .55
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(-.7, 1.7)
        ax.set_yticks([])
        ax.set_title(f'Escore do braço {ARM_LABEL[arm].lower()}', fontsize=9)
        ax.set_xlabel('escore do Ridge (não é probabilidade)')
    fig.suptitle(f'{NAME[family]} (família fora do treino) · origem {key}', fontsize=11, y=.995)
    save_fig(fig, f'V1_par_{family}', out)
    return dict(family=family, origin=key, real=real.video_id, fake=fake.video_id)


# ------------------------------------------------------------------ tables

def build_tables(d, out, coverage_table, forest):
    cnt = d.counts.copy()
    cnt['familia'] = cnt.family.map(NAME)
    t1 = cnt.pivot_table(index='familia', columns=['partition', 'label'], values='videos', aggfunc='sum').fillna(0).astype(int)
    t1.columns = [f'{p}/{l}' for p, l in t1.columns]
    t1 = t1.reset_index().rename(columns={'familia': 'Família avaliada'})
    save_table(t1, 'T1_composicao', 'Composição por fold: vídeos por partição e classe', out,
               'train = ajusta; inference = teste reservado; excluded = fora (comerciais de desenvolvimento e vídeos não usados).')
    contract = pd.DataFrame([
        ['Real de desenvolvimento', 'sim, em todos os folds', 'não'],
        ['Falso aberto de desenvolvimento', 'sim, exceto na própria família', 'não'],
        ['Real reservado (57 origens)', 'não', 'sim, em todos os folds'],
        ['Falso reservado', 'não', 'sim, só no fold da própria família'],
        ['Comercial de desenvolvimento', 'não', 'não']], columns=['Vídeo', 'Pode ajustar o modelo', 'Recebe escore'])
    save_table(contract, 'T2_contrato_fold', 'Contrato por fold', out, 'Define quem treina e quem é pontuado.')
    inv = pd.read_csv(ROOT / d.spec['representation']['inventory'])
    t3 = inv.groupby('family').agg(atributos=('gold_column', 'size'), espaciais=('derivative_order', lambda s: int((s == 0).sum())),
                                   temporais=('derivative_order', lambda s: int((s > 0).sum()))).reset_index()
    t3 = t3.rename(columns={'family': 'Família'})
    t3.loc[len(t3)] = ['Total', int(t3.atributos.sum()), int(t3.espaciais.sum()), int(t3.temporais.sum())]
    save_table(t3, 'T3_catalogo_sinais', 'Atributos por família de sinal (inventário atual)', out,
               'Soma = 609 atributos (285 espaciais + 324 temporais) por tipo regional.')
    p = d.spec
    t4 = pd.DataFrame([
        ['Janela e amostragem', f"{p['sampling']['sampling_window_s']} s, {p['sampling']['max_frames']} observações a {p['sampling']['sample_fps']} Hz nominais, maior lado ≤ {p['sampling']['max_frame_size']} px"],
        ['Regiões', 'rosto, olhos, boca, corpo (máscara de pessoa ∩ associação geométrica) e fundo; MediaPipe pré-treinado'],
        ['Resumo espacial', 'mediana dos valores finitos entre quadros'],
        ['Resumo temporal', f"mediana do módulo de d1 e d2; suporte mínimo {p['representation']['min_support']} derivadas; NaN sem suporte"],
        ['Pré-processamento', f"cobertura ≥ {p['preprocessing']['min_coverage']:.0%}, mediana/IQR do treino, clip ±{p['preprocessing']['clip']:g}"],
        ['Classificador', f"Ridge ponderado por classe, λ = {p['estimator']['penalty']:g}, intercepto livre, escore não calibrado"],
        ['Partição', f"origem = cenário/clipe; reserva {p['evaluation']['source_holdout_fraction']:.0%}; dobras internas {p['evaluation']['inner_folds']}; semente {p['evaluation']['seed']}"],
        ['Incerteza', f"IC percentil 95%, {p['evaluation']['bootstrap_repeats']} reamostragens de origens, semente {p['evaluation']['bootstrap_seed']}"]],
        columns=['Parâmetro', 'Valor congelado'])
    save_table(t4, 'T4_parametros', 'Parâmetros congelados do método', out, 'Fonte: methodology/protocol.json.')
    rows = []
    for fam in FOLDS:
        s, c = d.metric('spatial', fam, 'auroc'), d.metric('combined', fam, 'auroc')
        q = d.metric('Q_availability', fam, 'auroc')
        rows.append([NAME[fam], 'aberta' if fam in FAMILIES else 'comercial', ci(s, 'auroc'), ci(c, 'auroc'), ci(q, 'auroc')])
    for grp, lab in (('open', 'Macro das abertas'), ('commercial', 'Macro dos comerciais')):
        vals = []
        for arm in ('spatial', 'combined', 'Q_availability'):
            r = d.metrics[(d.metrics.arm == arm) & (d.metrics.group == grp) & (d.metrics.family == 'macro') & (d.metrics.rule == 'youden')].iloc[0]
            vals.append(ci(r, 'auroc'))
        rows.append([lab, grp, *vals])
    t5 = pd.DataFrame(rows, columns=['Fold', 'Grupo', 'AUROC espacial [IC 95%]', 'AUROC espacial + temporal [IC 95%]', 'AUROC controle Q [IC 95%]'])
    save_table(t5, 'T5_auroc_por_fold', 'AUROC por fold e braço (reservado)', out, 'IC percentil 95% por origem, condicional aos modelos.')
    d_rows = [[NAME[f], f'{forest["point"][i, 0]:.3f}'.replace('.', ','), f'{forest["point"][i, 1]:.3f}'.replace('.', ','),
               f'{forest["point"][i, 2]:+.3f} [{forest["per_ci"][i, 0]:+.3f}; {forest["per_ci"][i, 1]:+.3f}]'.replace('.', ',')]
              for i, f in enumerate(FAMILIES)]
    d_rows.append(['Média (primário)', '', '', f'{forest["macro"]:+.3f} [{forest["macro_ci"][0]:+.3f}; {forest["macro_ci"][1]:+.3f}]'.replace('.', ',')])
    save_table(pd.DataFrame(d_rows, columns=['Família', 'AUROC espacial', 'AUROC espacial + temporal', 'Δ [IC 95%]']), 'T5b_contraste_primario',
               'Contraste primário por família e média', out, 'O confirmatório é só a média; IC por família é descritivo.')
    cols = ['tpr', 'tnr', 'precision', 'f1', 'balanced_accuracy', 'mcc', 'eer', 'pauc_fpr10', 'tpr_at_fpr05']
    t6 = []
    for arm in ('spatial', 'combined'):
        for fam in FOLDS:
            r = d.metric(arm, fam, 'auroc')
            thr = d.threshold(arm, fam)
            t6.append([ARM_LABEL[arm], NAME[fam], f'{thr:.3f}'.replace('.', ','), *[f3(r[c]) if pd.notna(r[c]) else '—' for c in cols]])
    save_table(pd.DataFrame(t6, columns=['Braço', 'Fold', 'Limiar', 'TPR', 'TNR', 'Precisão', 'F1', 'Acc. bal.', 'MCC', 'EER', 'pAUC (FPR≤0,1)', 'TPR@FPR 5%']),
               'T6_metricas_limiar', 'Métricas de limiar (T-Youden do treino) e sem limiar, por fold', out,
               'Limiar fixado no treino; EER e pAUC não dependem dele.')
    t8 = []
    for fam in COMMERCIAL:
        row = []
        for arm in ('spatial', 'combined', 'Q_availability'):
            r = d.metric(arm, fam, 'auroc')
            row += [ci(r, 'auroc'), f3(r.tpr), f3(r.tnr)]
        t8.append([NAME[fam], *row])
    t8 = pd.DataFrame(t8, columns=['Gerador', 'Espacial AUROC', 'TPR', 'TNR', 'Esp.+temp. AUROC', 'TPR', 'TNR', 'Q AUROC', 'TPR', 'TNR'])
    save_table(t8, 'T8_comerciais', 'Geradores comerciais (avaliação secundária e descritiva)', out,
               'Limiar vem do treino com famílias abertas; TNR é igual entre comerciais por usar os mesmos 57 reais.')
    save_table(coverage_table, 'T9_cobertura', 'Cobertura de regiões (% de vídeos) por grupo', out, 'n = vídeos do grupo.')
    t7 = pd.DataFrame([
        ['Contraste primário (espacial + temporal vs espacial)', 'Executado', 'Resultado principal (inconclusivo)'],
        ['Métricas secundárias e limiar (emenda 1)', 'Executado', 'Secundário, descritivo'],
        ['Controle de disponibilidade Q', 'Executado', 'Secundário'],
        ['Geradores comerciais', 'Executado', 'Secundário, descritivo'],
        ['Validação interna, pilotos e revisão regional', 'Executado em desenvolvimento', 'Exploratório'],
        ['Outros classificadores (logística, RF, boosting)', 'Em avaliação (emenda 2)', 'Sensibilidade pós-hoc, se aprovada'],
        ['Perturbações, controles de movimento/duração/FPS, real × real, baseline de metadados, calibração', 'Sem código', 'Fora do escopo; limitação']],
        columns=['Item', 'Estado', 'Tratamento no artigo'])
    save_table(t7, 'T7_escopo', 'Escopo real do trabalho', out, 'Separa o que foi feito do que fica como limitação.')


# ------------------------------------------------------------------ orchestration

def copy_existing(out):
    """Illustrative panels already produced by older scripts (copied, not regenerated)."""
    targets = {'F4_painel_forense_HunyuanVideo_1.5.png': ROOT / 'data/reports/df26_eda/HunyuanVideo_1.5_01.png',
               'F4_painel_forense_LTX_2.3.png': ROOT / 'data/reports/df26_eda/LTX_2.3_01.png',
               'F4_painel_forense_Wan_2.2.png': ROOT / 'data/reports/df26_eda/Wan_2.2_01.png',
               'F3_regioes_mediapipe_exemplo.png': ROOT / 'docs/img/regions_mediapipe_frame_0.png'}
    done = []
    (out / 'figuras').mkdir(parents=True, exist_ok=True)
    for name, src in targets.items():
        if src.is_file():
            shutil.copyfile(src, out / 'figuras' / name)
            done.append(name)
    register('F4', 'Painel forense de um quadro (RGB, Sobel, |Laplaciano|, LBP, resíduo, FFT, diferença entre quadros)',
             'Operadores forenses aplicados ao mesmo par real/falso (copiados da EDA, `eda/forensic_panels.py`).',
             'Mostra o que cada operador enxerga no quadro.', 'Ilustrativo: não é mapa de atribuição nem prova de síntese.')
    register('F3', 'Regiões do MediaPipe em um quadro (exemplo)', 'Sobreposição das regiões em um quadro (`visualize_regions.py`).',
             'Cada caixa é uma região (rosto, olhos, boca…).', 'Um exemplo; para falhas, ver data/reports/df26_freeze_audit/audit/case_*.png.')
    return done


def write_readme(out, generated):
    lines = ['# Figuras e tabelas dos resultados', '',
             'Gerado por `methodology/make_figures.py` a partir dos artefatos do benchmark (`results/`, `secondary_metrics/`, `export/`). '
             'Não treina nada e não altera nenhum resultado. Para regenerar: `.venv/bin/python -m methodology.make_figures`.', '',
             'Cada item abaixo traz **o que mostra, como ler e o limite**, para servir de base às legendas e ao texto.', '']
    for key in sorted(CAPTIONS):
        c = CAPTIONS[key]
        lines += [f'## {key}. {c["title"]}', '', f'- **O que mostra:** {c["shows"]}', f'- **Como ler:** {c["read"]}']
        if c['limit']:
            lines.append(f'- **Limite:** {c["limit"]}')
        files = sorted(p for p in generated if p.name.startswith(key + '_') or p.name.startswith(key + '.'))
        if files:
            lines.append('- **Arquivos:** ' + ', '.join(f'`{p.relative_to(out)}`' for p in files))
        lines.append('')
    (out / 'README.md').write_text('\n'.join(lines))


# ------------------------------------------------------------------ Emenda 2 (sensibilidade ao classificador)

MODEL_NAME = {'ridge': 'Ridge (primário)', 'logreg': 'Regressão logística', 'random_forest': 'Random Forest', 'hist_boosting': 'Boosting'}
MODEL_ORDER = list(MODEL_NAME)
MODEL_COLOR = {'ridge': '#222222', 'logreg': '#0072B2', 'random_forest': '#009E73', 'hist_boosting': '#D55E00'}

register('F14', 'Sensibilidade ao classificador: AUROC por fold (Emenda 2, pós-hoc)',
         'AUROC de cada classificador (Ridge, logística, Random Forest, boosting) nos braços espacial (painel superior) e espacial + temporal (inferior), por fold, com IC 95% por origem.',
         'Compare pontos do mesmo fold e braço. Se os modelos concordam, a conclusão não depende do classificador. Se um modelo se destaca só no braço combinado, a informação temporal é explorada de forma não linear.',
         'Análise pós-hoc, descritiva. Não há modelo "vencedor": o Ridge segue como resultado principal. Os mesmos 57 reais reservados aparecem em todos os folds.')

register('F15', 'Sensibilidade ao classificador: Δ de AUROC (combinado − espacial) por modelo',
         'Diferença de AUROC entre os braços nos mesmos vídeos, por classificador, na média das 3 famílias abertas e na média dos 4 comerciais.',
         'À direita de zero favorece o braço com derivados temporais. O IC é percentil 95% por origem, condicional aos modelos ajustados.',
         'Descritivo, sem correção de multiplicidade. O IC do Ridge é o do endpoint primário e os demais são exploratórios.')


def _sens(release):
    directory = Path(release) / 'model_sensitivity'
    if not directory.exists():
        return None
    m = pd.read_csv(directory / 'metrics.csv')
    r = pd.read_csv(Path(release) / 'secondary_metrics/metrics.csv').assign(model='ridge')
    metrics = pd.concat([m, r[r.arm.isin(['spatial', 'combined'])]], ignore_index=True)
    dm = pd.read_csv(directory / 'arm_deltas.csv')
    dr = pd.read_csv(Path(release) / 'secondary_metrics/arm_deltas.csv').assign(model='ridge')
    return dict(metrics=metrics, deltas=pd.concat([dm, dr], ignore_index=True),
                selected=pd.read_csv(directory / 'selected_hyperparameters.csv'))


def fig_sens_auroc(sens, out):
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7), sharex=True, sharey=True)
    off = {m: (i - 1.5) * .17 for i, m in enumerate(MODEL_ORDER)}
    for ax, arm in zip(axes, ('spatial', 'combined')):
        for j, fam in enumerate(FOLDS):
            group = 'open' if fam in FAMILIES else 'commercial'
            for model in MODEL_ORDER:
                r = sens['metrics'][(sens['metrics'].model == model) & (sens['metrics'].arm == arm) & (sens['metrics'].family == fam)
                                    & (sens['metrics'].group == group) & (sens['metrics'].rule == 'youden')].iloc[0]
                ax.errorbar(j + off[model], r.auroc, yerr=[[r.auroc - r.auroc_lo], [r.auroc_hi - r.auroc]], fmt='o', ms=5, capsize=2.5,
                            color=MODEL_COLOR[model], label=MODEL_NAME[model] if j == 0 else None)
        ax.axhline(.5, color='#777777', ls='--', lw=1)
        ax.axvline(2.5, color='#BBBBBB', lw=1)
        ax.set_title(f'Braço {ARM_LABEL[arm].lower()}', fontsize=10, loc='left')
        ax.set_ylabel('AUROC')
        ax.set_ylim(.3, 1.02)
    axes[0].legend(loc='lower left', frameon=False, ncol=4, fontsize=8)
    axes[1].set_xticks(range(len(FOLDS)), [NAME[f] for f in FOLDS])
    fig.tight_layout()
    save_fig(fig, 'F14_sensibilidade_auroc', out)


def fig_sens_delta(sens, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, (group, title) in zip(axes, (('open', 'Famílias abertas (média de 3)'), ('commercial', 'Comerciais (média de 4)'))):
        for i, model in enumerate(MODEL_ORDER):
            r = sens['deltas'][(sens['deltas'].model == model) & (sens['deltas'].group == group) & (sens['deltas'].rule == 'youden')
                               & (sens['deltas'].metric == 'auroc')].iloc[0]
            ax.plot([r.lo, r.hi], [i, i], color=MODEL_COLOR[model], lw=2.4)
            ax.plot(r.delta, i, 'o', color=MODEL_COLOR[model], ms=7)
            ax.text(r.hi + .006, i, f'{r.delta:+.3f}'.replace('.', ','), va='center', fontsize=8)
        ax.axvline(0, color='#777777', ls='--')
        ax.set_yticks(range(len(MODEL_ORDER)), [MODEL_NAME[m] for m in MODEL_ORDER])
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('ΔAUROC (combinado − espacial)')
        ax.grid(axis='y', visible=False)
    fig.tight_layout()
    save_fig(fig, 'F15_sensibilidade_delta', out)


def sens_tables(sens, out):
    m, dl = sens['metrics'], sens['deltas']
    rows = []
    for group, label in (('open', 'Abertas'), ('commercial', 'Comerciais')):
        for model in MODEL_ORDER:
            row = [label, MODEL_NAME[model]]
            for arm in ('spatial', 'combined'):
                r = m[(m.model == model) & (m.arm == arm) & (m.group == group) & (m.family == 'macro') & (m.rule == 'youden')].iloc[0]
                row.append(f'{f3(r.auroc)} [{f3(r.auroc_lo)}; {f3(r.auroc_hi)}]')
            r = dl[(dl.model == model) & (dl.group == group) & (dl.rule == 'youden') & (dl.metric == 'auroc')].iloc[0]
            row.append(f'{f3(r.delta)} [{f3(r.lo)}; {f3(r.hi)}]')
            rows.append(row)
    save_table(pd.DataFrame(rows, columns=['Grupo', 'Modelo', 'AUROC espacial', 'AUROC espacial + temporal', 'Δ (comb. − esp.)']),
               'T10_sensibilidade_macro', 'Sensibilidade ao classificador: AUROC macro por grupo e braço (pós-hoc)', out,
               'Macro = média não ponderada dos folds do grupo. IC percentil 95% por origem. Ridge é o resultado principal.')
    rows = []
    for fam in FOLDS:
        group = 'open' if fam in FAMILIES else 'commercial'
        for model in MODEL_ORDER:
            row = [NAME[fam], MODEL_NAME[model]]
            for arm in ('spatial', 'combined'):
                r = m[(m.model == model) & (m.arm == arm) & (m.group == group) & (m.family == fam) & (m.rule == 'youden')].iloc[0]
                row += [f3(r.auroc), f3(r.tpr), f3(r.tnr), f3(r.balanced_accuracy)]
            rows.append(row)
    cols = ['Fold', 'Modelo'] + [f'{k} ({a})' for a in ('esp.', 'comb.') for k in ('AUROC', 'TPR', 'TNR', 'Acc. bal.')]
    save_table(pd.DataFrame(rows, columns=cols), 'T11_sensibilidade_por_fold',
               'Sensibilidade ao classificador: AUROC e ponto de operação T-Youden por fold', out,
               'TPR/TNR sob o limiar T-Youden do treino. AUROC alto com TPR/TNR desequilibrados indica deslocamento de limiar.')
    sel = sens['selected'].copy()
    sel['config'] = sel.config.map(lambda c: ', '.join(f'{k}={v}' for k, v in json.loads(c).items()))
    sel = sel[sel.family.isin(FAMILIES)]
    save_table(pd.DataFrame({'Fold': sel.family.map(NAME), 'Modelo': sel.model.map(MODEL_NAME), 'Braço': sel.arm.map(ARM_LABEL),
                             'Configuração escolhida': sel.config, 'AUROC OOF (treino)': sel.oof_auroc.map(f3)}),
               'T12_hiperparametros', 'Hiperparâmetros escolhidos na validação interna por origem (folds abertos)', out,
               'Escolha só com dados de treino. O AUROC OOF do treino é otimista por ter sido usado na seleção.')


# ------------------------------------------------------------------ Emenda 3: codificação e calibração

register('F16', 'Codificação dos arquivos por grupo (Emenda 3, pós-hoc)',
         'Esquerda: bits por pixel (bpp) de cada vídeo por grupo (real e famílias geradoras), com a faixa de corte 0,07. Direita: taxa de quadros por grupo.',
         'Se os grupos ocupam faixas diferentes, a codificação sozinha pode separar real e falso. Os falsos abertos concentram-se em bpp baixo; Wan 2.2 é todo 16 fps e Wan 2.6 todo 30 fps.',
         'Metadados do arquivo inteiro, não da janela de 4 s. Mostra disponibilidade de um atalho, não prova que o modelo o use.')
register('F17', 'Controles só com metadados × braços (Emenda 3, pós-hoc)',
         'AUROC por fold de modelos que veem apenas metadados de codificação (todos; só compressão; só tempo) ao lado dos braços espacial e espacial + temporal.',
         'Um controle de metadados próximo ou acima dos braços indica que a codificação é um atalho disponível. Um controle muito abaixo indica que os braços usam algo além disso.',
         'Não é causal: metadados não capturam tudo o que a compressão faz nos pixels. O controle definitivo é recodificar todos os vídeos (próximo passo).')
register('F18', 'AUROC dos braços por faixa de codificação (Emenda 3, pós-hoc)',
         'AUROC dos braços (Ridge, Random Forest, boosting) por faixa de bpp e por classe de FPS, nos escores fora da dobra do treino (sem reservados nem comerciais). Estratos com menos de 10 vídeos por classe não são estimados.',
         'Se o AUROC se mantém dentro de uma faixa de codificação semelhante, a separação não se explica só pela codificação. Se cai para perto de 0,5, o atalho explica boa parte.',
         'Descritivo. Estratos de reais com bpp baixo são pequenos. Faixas definidas antes da análise (Emenda 3).')
register('F19', 'Diagrama de confiabilidade após calibração Platt (Emenda 3, pós-hoc)',
         'Probabilidade prevista × frequência observada de falsos nos reservados, braço combinado, calibrador ajustado só no treino. Uma linha por fold.',
         'Próximo da diagonal = bem calibrado. Linhas abaixo da diagonal = probabilidade superestimada.',
         'Calibração balanceada ignora a mudança de prevalência entre treino e teste. Calibrar não muda a AUROC nem resolve o deslocamento do limiar entre geradores.')

ENC_COLOR = {'Real': '#009E73', 'HunyuanVideo_1.5': '#CC79A7', 'LTX_2.3': '#E69F00', 'Wan_2.2': '#D55E00', 'Grok_Imagine': '#0072B2',
             'Kling_3.0': '#56B4E9', 'Veo_3.1': '#7F7F7F', 'Wan_2.6': '#B42087'}
ENC_ORDER = list(ENC_COLOR)


def _enc(release):
    directory = Path(release) / 'encoding_calibration'
    if not directory.exists():
        return None
    out = {n: pd.read_csv(directory / f'{n}.csv') for n in ('video_metadata', 'encoding_by_group', 'metadata_controls_metrics',
                                                          'strata_auroc', 'calibration_metrics', 'calibration_bins', 'verification')}
    return out


def _groups(d, manifest_path=MANIFEST):
    m = pd.read_csv(manifest_path)
    plan = contract(m).drop_duplicates('video_id').set_index('video_id')
    return plan.label.where(plan.label.eq('Real'), plan.df26_generator_family)


def fig_encoding(enc, out, groups):
    meta = enc['video_metadata'].set_index('video_id')
    meta = meta.assign(group=groups.reindex(meta.index).replace({'Fake': np.nan}))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    rng = np.random.default_rng(26)
    ax = axes[0]
    for i, g in enumerate(ENC_ORDER):
        v = meta.loc[meta.group == g, 'bpp'].to_numpy()
        ax.scatter(i + rng.uniform(-.28, .28, len(v)), v, s=6, alpha=.35, color=ENC_COLOR[g], linewidths=0)
        ax.plot([i - .35, i + .35], [np.median(v)] * 2, color='black', lw=1.6)
    ax.axhline(.07, color='#777777', ls='--', lw=1)
    ax.text(len(ENC_ORDER) - .5, .072, 'corte 0,07', ha='right', va='bottom', fontsize=8, color='#555555')
    ax.set_yscale('log')
    ax.set_xticks(range(len(ENC_ORDER)), [NAME.get(g, g) for g in ENC_ORDER], rotation=30, ha='right')
    ax.set_ylabel('bits por pixel (escala log); traço = mediana')
    ax.set_title('Taxa de bits por pixel', fontsize=10, loc='left')
    ax = axes[1]
    classes = [(16, '16 fps'), (24, '24 fps'), (25, '25 fps'), (30, '30 fps'), (50, '50 fps')]
    share = pd.DataFrame({g: [float((meta.loc[meta.group == g, 'fps'].round() == c).mean()) for c, _ in classes] for g in ENC_ORDER}, index=[l for _, l in classes])
    bottom = np.zeros(len(ENC_ORDER))
    palette = ['#D55E00', '#0072B2', '#56B4E9', '#E69F00', '#999999']
    for (c, label), color in zip(classes, palette):
        ax.barh(range(len(ENC_ORDER)), share.loc[label].to_numpy(), left=bottom, color=color, label=label)
        bottom += share.loc[label].to_numpy()
    ax.set_yticks(range(len(ENC_ORDER)), [NAME.get(g, g) for g in ENC_ORDER])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel('fração dos vídeos do grupo')
    ax.set_title('Taxa de quadros', fontsize=10, loc='left')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.18), ncol=5, frameon=False, fontsize=8)
    ax.grid(axis='y', visible=False)
    fig.tight_layout()
    save_fig(fig, 'F16_codificacao_por_grupo', out)


META_LABEL = {'meta_all__ridge': 'Metadados (todos), Ridge', 'meta_all__hist_boosting': 'Metadados (todos), boosting',
              'meta_compression__ridge': 'Só compressão, Ridge', 'meta_timing__ridge': 'Só tempo (FPS/duração), Ridge'}
META_COLOR = {'meta_all__ridge': '#7F7F7F', 'meta_all__hist_boosting': '#444444', 'meta_compression__ridge': '#CC79A7',
              'meta_timing__ridge': '#E69F00', 'spatial': '#0072B2', 'combined': '#D55E00'}


def _meta_auroc(enc, arm, fam):
    m = enc['metadata_controls_metrics']
    r = m[(m.arm == arm) & (m.family == fam) & (m.rule == 'youden') & (m.group.isin(['open', 'commercial']))].iloc[0]
    return r.auroc, r.auroc_lo, r.auroc_hi


def fig_meta_controls(enc, sens, out):
    names = list(META_LABEL) + ['spatial', 'combined']
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    off = {n: (i - (len(names) - 1) / 2) * .11 for i, n in enumerate(names)}
    for j, fam in enumerate(FOLDS):
        group = 'open' if fam in FAMILIES else 'commercial'
        for n in names:
            if n in ('spatial', 'combined'):
                r = sens['metrics'][(sens['metrics'].model == 'ridge') & (sens['metrics'].arm == n) & (sens['metrics'].family == fam)
                                    & (sens['metrics'].group == group) & (sens['metrics'].rule == 'youden')].iloc[0]
                a, lo, hi = r.auroc, r.auroc_lo, r.auroc_hi
                label = f'Braço {ARM_LABEL[n].lower()}, Ridge'
            else:
                a, lo, hi = _meta_auroc(enc, n, fam)
                label = META_LABEL[n]
            ax.errorbar(j + off[n], a, yerr=[[a - lo], [hi - a]], fmt='o' if n not in ('spatial', 'combined') else 's', ms=5,
                        capsize=2, color=META_COLOR[n], label=label if j == 0 else None)
    ax.axhline(.5, color='#777777', ls='--', lw=1)
    ax.axvline(2.5, color='#BBBBBB', lw=1)
    ax.set_xticks(range(len(FOLDS)), [NAME[f] for f in FOLDS])
    ax.set_ylabel('AUROC (Fake = positivo)')
    ax.set_ylim(-.02, 1.05)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.1), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    save_fig(fig, 'F17_controle_metadados', out)


def fig_strata(enc, out):
    s = enc['strata_auroc']
    s = s[s.base == 'train_oof']
    combos = [('ridge', 'Ridge'), ('random_forest', 'Random Forest'), ('hist_boosting', 'Boosting')]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, (var, title, bands) in zip(axes, (('bpp', 'Faixa de bits por pixel', ['bpp<0.07', 'bpp 0.07-0.15', 'bpp>=0.15']),
                                              ('fps', 'Classe de taxa de quadros', ['fps=16', 'fps=24', 'fps>=25']))):
        x = np.arange(len(bands))
        keys = [(m, a) for m, _ in combos for a in ('spatial', 'combined')]
        width = .8 / len(keys)
        for k, (m, a) in enumerate(keys):
            for i, b in enumerate(bands):
                r = s[(s.model == m) & (s.arm == a) & (s.stratifier == var) & (s.band == b)].iloc[0]
                xpos = i - .4 + width * (k + .5)
                color = MODEL_COLOR[m]
                if np.isfinite(r.auroc):
                    ax.bar(xpos, r.auroc, width * .9, color=color, alpha=1 if a == 'combined' else .45,
                           yerr=[[r.auroc - r.lo], [r.hi - r.auroc]], error_kw=dict(lw=.8))
        for i, b in enumerate(bands):
            if s[(s.stratifier == var) & (s.band == b)].auroc.isna().all():
                ax.text(i, .7, 'não estimado\n(menos de 10 vídeos\nem uma classe)', ha='center', va='center', fontsize=8, color='#777777')
        n = {b: s[(s.model == 'ridge') & (s.arm == 'combined') & (s.stratifier == var) & (s.band == b)].iloc[0] for b in bands}
        ax.set_xticks(x, [f'{b}\n{int(n[b].n_real)} reais / {int(n[b].n_fake)} falsos' for b in bands], fontsize=8)
        ax.axhline(.5, color='#777777', ls='--', lw=1)
        ax.set_xlim(-.6, 2.6)
        ax.set_ylim(.4, 1.02)
        ax.set_title(title, fontsize=10, loc='left')
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('AUROC (escores fora da dobra do treino)')
    handles = [plt.Rectangle((0, 0), 1, 1, color=MODEL_COLOR[m], alpha=.45 if a == 'spatial' else 1) for m, _ in combos for a in ('spatial', 'combined')]
    labels = [f'{n} · {ARM_LABEL[a].lower()}' for _, n in combos for a in ('spatial', 'combined')]
    fig.legend(handles, labels, loc='lower center', ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(.5, -.04))
    fig.tight_layout()
    save_fig(fig, 'F18_auroc_por_codificacao', out)


def fig_reliability(enc, out):
    b = enc['calibration_bins']
    b = b[(b.model == 'ridge') & (b.arm == 'combined') & (b.method == 'platt')]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True, sharey=True)
    for ax, (fams, title) in zip(axes, ((FAMILIES, 'Famílias abertas'), (COMMERCIAL, 'Comerciais'))):
        for fam in fams:
            part = b[b.family == fam]
            ax.plot(part.mean_predicted, part.observed, 'o-', ms=4, label=NAME[fam])
        ax.plot([0, 1], [0, 1], color='#777777', ls='--', lw=1)
        ax.set_title(title, fontsize=10, loc='left')
        ax.set_xlabel('probabilidade prevista (5 faixas de mesma frequência)')
        ax.legend(frameon=False, fontsize=8, loc='upper left')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel('fração observada de falsos')
    fig.tight_layout()
    save_fig(fig, 'F19_confiabilidade_platt', out)


def enc_tables(enc, sens, out):
    g = enc['encoding_by_group'].set_index('group').loc[ENC_ORDER].reset_index()
    save_table(pd.DataFrame({'Grupo': g.group.map(lambda x: NAME.get(x, x)), 'Vídeos': g.n, 'FPS (mín–máx)': [f'{a:g}–{b:g}' for a, b in zip(g.fps_min, g.fps_max)],
                             'FPS mediano': g.fps_median.map(lambda x: f'{x:g}'), 'Duração mediana (s)': g.duration_median.map(lambda x: f'{x:.2f}'.replace('.', ',')),
                             'Taxa de bits mediana (Mb/s)': (g.bit_rate_median / 1e6).map(lambda x: f'{x:.2f}'.replace('.', ',')),
                             'bpp mediano': g.bpp_median.map(f3), 'Fração com bpp<0,07': g.share_bpp_lt_007.map(f3), 'Codec': g.codecs}),
               'T13_codificacao_por_grupo', 'Codificação dos arquivos por grupo (metadados do arquivo, ffprobe)', out,
               'Todos os vídeos são H.264 1280×720. bpp = taxa de bits / (largura × altura × fps).')
    m = enc['metadata_controls_metrics']
    rows = []
    for fam in (*FOLDS, 'macro_open', 'macro_commercial'):
        row = [NAME.get(fam, 'Macro abertas' if fam == 'macro_open' else 'Macro comerciais')]
        for arm in META_LABEL:
            if fam.startswith('macro'):
                group = 'open' if fam == 'macro_open' else 'commercial'
                r = m[(m.arm == arm) & (m.group == group) & (m.family == 'macro') & (m.rule == 'youden')].iloc[0]
            else:
                group = 'open' if fam in FAMILIES else 'commercial'
                r = m[(m.arm == arm) & (m.group == group) & (m.family == fam) & (m.rule == 'youden')].iloc[0]
            row.append(f'{f3(r.auroc)} [{f3(r.auroc_lo)}; {f3(r.auroc_hi)}]')
        for arm in ('spatial', 'combined'):
            group = ('open' if fam in FAMILIES or fam == 'macro_open' else 'commercial')
            family = 'macro' if fam.startswith('macro') else fam
            r = sens['metrics'][(sens['metrics'].model == 'ridge') & (sens['metrics'].arm == arm) & (sens['metrics'].group == group)
                                & (sens['metrics'].family == family) & (sens['metrics'].rule == 'youden')].iloc[0]
            row.append(f'{f3(r.auroc)} [{f3(r.auroc_lo)}; {f3(r.auroc_hi)}]')
        rows.append(row)
    save_table(pd.DataFrame(rows, columns=['Fold', *META_LABEL.values(), 'Braço espacial (Ridge)', 'Braço combinado (Ridge)']),
               'T14_controle_metadados', 'AUROC de controles só com metadados × braços (pós-hoc)', out,
               'Controles não usam nenhum descritor de sinal. IC percentil 95% por origem.')
    s = enc['strata_auroc']
    rows = []
    for _, r in s.iterrows():
        rows.append([{'train_oof': 'Treino (OOF)', 'reserved_open': 'Reservados abertos', 'reserved_commercial': 'Reservados comerciais'}[r.base],
                     MODEL_NAME[r.model], ARM_LABEL[r.arm], r.stratifier, r.band, int(r.n_real), int(r.n_fake),
                     'NA' if not np.isfinite(r.auroc) else f'{f3(r.auroc)} [{f3(r.lo)}; {f3(r.hi)}]'])
    save_table(pd.DataFrame(rows, columns=['Base', 'Modelo', 'Braço', 'Estratificador', 'Faixa', 'Reais', 'Falsos', 'AUROC [IC 95%]']),
               'T15_auroc_por_codificacao', 'AUROC dos braços por faixa de codificação (pós-hoc)', out,
               'NA = menos de 10 vídeos em alguma classe. Base "Treino (OOF)": escores fora da dobra, sem reservados.')
    c = enc['calibration_metrics']
    rows = []
    for fam in FOLDS:
        for model in ('ridge', 'hist_boosting'):
            for method in ('platt', 'isotonic'):
                r = c[(c.family == fam) & (c.model == model) & (c.arm == 'combined') & (c.method == method)].iloc[0]
                rows.append([NAME[fam], MODEL_NAME[model], method, f3(r.prevalence), f3(r.mean_predicted), f3(r.brier), f3(r.log_loss), f3(r.ece5),
                             f3(r.auroc), f3(r.tpr_p05), f3(r.tnr_p05)])
    save_table(pd.DataFrame(rows, columns=['Fold', 'Modelo', 'Calibrador', 'Prevalência de falsos', 'Prob. média prevista', 'Brier', 'Log-loss',
                                           'ECE (5 faixas)', 'AUROC', 'TPR (p ≥ 0,5)', 'TNR (p < 0,5)']),
               'T16_calibracao', 'Calibração dos escores do braço combinado (calibrador ajustado só no treino; pós-hoc)', out,
               'Platt mantém a AUROC; a isotônica pode criar empates. TPR/TNR no corte fixo p = 0,5.')


# ------------------------------------------------------------------ Emenda 4: ensemble final

register('F20', 'Ensemble final × membros: AUROC por fold (Emenda 4, pós-hoc)',
         'AUROC do ensemble (média das probabilidades calibradas de Ridge, Random Forest e boosting) e de cada membro, braço combinado, nos 7 folds.',
         'Compare as barras do mesmo fold. O ensemble só ajuda se ficar acima do melhor membro; ficar entre os membros indica apenas média.',
         'Pós-hoc, descritivo, sem IC. O ensemble herda a dependência de codificação (Emenda 3): cai nos folds de 16 e 30 fps (Wan 2.2 e Wan 2.6).')

ENS_ORDER = ('ridge', 'random_forest', 'hist_boosting', 'ensemble')
ENS_NAME = {'ridge': 'Ridge', 'random_forest': 'Random Forest', 'hist_boosting': 'Boosting', 'ensemble': 'Ensemble final'}
ENS_COLOR = {'ridge': '#222222', 'random_forest': '#009E73', 'hist_boosting': '#D55E00', 'ensemble': '#B42087'}


def _ens(release):
    path = Path(release) / 'final_model_eval/metrics.csv'
    return pd.read_csv(path) if path.exists() else None


def fig_ensemble(ens, out):
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    width = .2
    for k, model in enumerate(ENS_ORDER):
        vals = [ens[(ens.family == f) & (ens.model == model)].auroc.iloc[0] for f in FOLDS]
        ax.bar([j + (k - 1.5) * width for j in range(len(FOLDS))], vals, width, color=ENS_COLOR[model], label=ENS_NAME[model])
    ax.axhline(.5, color='#777777', ls='--', lw=1)
    ax.axvline(2.5, color='#BBBBBB', lw=1)
    ax.set_xticks(range(len(FOLDS)), [NAME[f] for f in FOLDS])
    ax.set_ylabel('AUROC')
    ax.set_ylim(.4, 1.02)
    ax.legend(frameon=False, ncol=4, fontsize=10, loc='upper center', bbox_to_anchor=(.5, -.1))
    ax.text(1, 1.005, 'famílias abertas', ha='center', fontsize=9, color='#555555')
    ax.text(4.5, 1.005, 'comerciais', ha='center', fontsize=9, color='#555555')
    fig.tight_layout()
    save_fig(fig, 'F20_ensemble_final', out)


def ens_table(ens, out):
    rows = []
    for fam in FOLDS:
        for model in ENS_ORDER:
            r = ens[(ens.family == fam) & (ens.model == model)].iloc[0]
            rows.append([NAME[fam], ENS_NAME[model], f3(r.auroc), f3(r.tpr_at_0_5), f3(r.tnr_at_0_5), f3(r.brier), int(r.n_real), int(r.n_fake)])
    for group, fams in (('Média abertas', FAMILIES), ('Média comerciais', COMMERCIAL)):
        for model in ENS_ORDER:
            part = ens[ens.family.isin(fams) & (ens.model == model)]
            rows.append([group, ENS_NAME[model], f3(part.auroc.mean()), f3(part.tpr_at_0_5.mean()), f3(part.tnr_at_0_5.mean()),
                         f3(part.brier.mean()), '', ''])
    save_table(pd.DataFrame(rows, columns=['Fold', 'Modelo', 'AUROC', 'TPR (p ≥ 0,5)', 'TNR (p < 0,5)', 'Brier', 'Reais', 'Falsos']),
               'T17_ensemble_final', 'Ensemble final e membros nos 7 folds (braço combinado; pós-hoc)', out,
               'Cada membro é calibrado por Platt no OOF do treino do fold; o ensemble é a média das probabilidades. Médias simples dos folds.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release', type=Path)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--only', default='', help='comma-separated keys, e.g. F5,F6,V1,tables')
    args = parser.parse_args()
    release = args.release or find_release()
    out = args.output
    only = {k.strip() for k in args.only.split(',') if k.strip()}

    def want(key):
        return not only or key in only

    d = Data(release)
    tables = VideoTables(d)
    forest = None
    coverage_table = None
    if want('F2'):
        fig_protocol(d, out)
    if want('F5'):
        fig_auroc(d, out)
    if want('F6') or want('F13') or want('tables'):
        forest = fig_forest(d, out)
    if want('F7'):
        fig_roc(d, out)
    if want('F8'):
        fig_confusion(d, out)
    if want('F9'):
        fig_shift(d, out)
    if want('F10'):
        fig_q(d, out)
    if want('F11') or want('tables'):
        coverage_table = fig_coverage(d, out)
    if want('F12'):
        fig_hist(d, out)
    if want('F13'):
        fig_internal(d, out, forest)
    examples = []
    if want('V1'):
        for fam in FAMILIES:
            examples.append(fig_pair(d, tables, fam, out))
    if want('tables'):
        build_tables(d, out, coverage_table, forest)
    sens = _sens(release)
    if sens is not None:
        if want('F14'):
            fig_sens_auroc(sens, out)
        if want('F15'):
            fig_sens_delta(sens, out)
        if want('tables'):
            sens_tables(sens, out)
    enc = _enc(release)
    if enc is not None and sens is not None:
        groups = _groups(d)
        if want('F16'):
            fig_encoding(enc, out, groups)
        if want('F17'):
            fig_meta_controls(enc, sens, out)
        if want('F18'):
            fig_strata(enc, out)
        if want('F19'):
            fig_reliability(enc, out)
        if want('tables'):
            enc_tables(enc, sens, out)
    ens = _ens(release)
    if ens is not None:
        if want('F20'):
            fig_ensemble(ens, out)
        if want('tables'):
            ens_table(ens, out)
    copy_existing(out)
    generated = [p for p in out.rglob('*') if p.is_file() and p.name not in ('README.md', 'manifest.json')]
    write_readme(out, generated)
    manifest = dict(release=str(release.relative_to(ROOT)) if release.is_relative_to(ROOT) else str(release),
                    inputs={name: sha256(release / name) for name in ('results/predictions.csv', 'results/open_endpoint.json',
                                                                      'secondary_metrics/metrics.csv', 'secondary_metrics/confusion.csv',
                                                                      'secondary_metrics/thresholds.csv', 'export/coverage.csv')},
                    script_sha256=sha256(Path(__file__)), examples=examples,
                    outputs={str(p.relative_to(out)): sha256(p) for p in sorted(generated)})
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f'{len(generated)} arquivos em {out}')


if __name__ == '__main__':
    main()
