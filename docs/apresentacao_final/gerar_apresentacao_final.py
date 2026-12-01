"""Deck final do TCC (resultados), mesma identidade visual da apresentação parcial.

Ferramenta manual de documentação, fora do DVC. Só lê figuras já geradas por
`methodology/make_figures.py` (docs/figuras_resultados/figuras). Não calcula resultados.

    .venv/bin/python docs/apresentacao_final/gerar_apresentacao_final.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FIG = ROOT / "docs/figuras_resultados/figuras"
LOGO = ROOT / "docs/apresentacao_parcial/assets/ceub.png"
PURPLE, MAGENTA, INK = "3C1550", "B42087", "25232A"
GRAY, PALE, TEAL = "64616B", "F3F1F5", "187B76"
WHITE, LINE, AMBER = "FFFFFF", "D9D4DF", "C77B12"
W, H = 13.333333, 7.5
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
prs.core_properties.title = "Detecção de vídeos gerados por IA: resultados"
prs.core_properties.author = "Guilherme Monteiro"
COUNT = [0]


def rgb(v):
    return RGBColor.from_string(v)


def text(s, value, x, y, w, h, size=20, bold=False, fill=INK, align=None):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(str(value).split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = p.space_after = Pt(0)
        p.line_spacing = 1.1
        if align:
            p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.name, r.font.size, r.font.bold = "Arial", Pt(size), bold
        r.font.color.rgb = rgb(fill)
    return box


def rect(s, x, y, w, h, fill=PALE, stroke=None):
    shape = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill:
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill)
    else:
        shape.fill.background()
    if stroke:
        shape.line.color.rgb = rgb(stroke)
        shape.line.width = Pt(1.25)
    else:
        shape.line.fill.background()
    return shape


def picture(s, path, x, y, w, h):
    iw, ih = Image.open(path).size
    f = min(w / iw, h / ih)
    pw, ph = iw * f, ih * f
    px, py = x + (w - pw) / 2, y + (h - ph) / 2
    s.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(pw), height=Inches(ph))
    return px, py, pw, ph


def new(title, section, source="", notes=""):
    COUNT[0] += 1
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, .09, PURPLE)
    text(s, section.upper(), .55, .30, 10.8, .28, 10, True, MAGENTA)
    text(s, title, .55, .72, 11.2, .80, 28, True, PURPLE)
    picture(s, LOGO, 11.85, .24, .95, .60)
    rect(s, .55, 6.91, 12.23, .012, LINE)
    text(s, f"{COUNT[0]:02d}", 12.15, 7.06, .6, .23, 11, True, PURPLE)
    if source:
        text(s, source, .55, 6.58, 12.1, .26, 10, False, GRAY)
    s.notes_slide.notes_text_frame.text = notes
    return s


def duel(s, left, right, y=1.62, h=.46, size=15, lc=PURPLE, rc=MAGENTA, x=.65, w=12.03):
    """Faixa 'X vs Y' que repete o tom do estudo em cada slide de comparação."""
    half = (w - .9) / 2
    for bx, label, col in ((x, left, lc), (x + half + .9, right, rc)):
        rect(s, bx, y, half, h, col)
        text(s, label, bx + .15, y + .105, half - .3, h - .1, size, True, WHITE, 2)
    rect(s, x + half + .1, y + .02, .7, h - .04, WHITE, LINE)
    text(s, "vs", x + half + .1, y + .105, .7, h - .1, size, True, GRAY, 2)


def bullets(s, items, x=.65, y=2.0, w=11.8, step=.85, size=22):
    for i, item in enumerate(items):
        rect(s, x, y + i * step + .11, .06, .23, MAGENTA)
        text(s, item, x + .23, y + i * step, w - .23, step - .12, size)


def callout(s, x, y, w, h, big, small, col=PURPLE):
    rect(s, x, y, w, h, PALE)
    rect(s, x, y, .06, h, col)
    text(s, big, x + .25, y + .10, w - .4, .5, 22, True, col)
    text(s, small, x + .25, y + .60, w - .4, h - .65, 13, False, INK)


def figure_slide(title, section, img, side, source, notes="", pair=None, fig_w=8.15):
    """Figura grande à esquerda e 2–3 cartões curtos à direita."""
    s = new(title, section, source, notes)
    top = 1.55
    if pair:
        duel(s, *pair)
        top = 2.25
    px, py, pw, ph = picture(s, FIG / img, .55, top, fig_w, 6.42 - top)
    n = len(side)
    gap = .18
    avail = 6.42 - top
    ch = (avail - gap * (n - 1)) / n
    for i, (big, small, col) in enumerate(side):
        callout(s, 8.95, top + i * (ch + gap), 3.83, ch, big, small, col)
    return s


def table(s, headers, rows, widths, y=2.0, row_h=.7, size=16, bold_first=False):
    shape = s.shapes.add_table(len(rows) + 1, len(headers), Inches(.6), Inches(y), Inches(sum(widths)),
                               Inches(row_h * (len(rows) + 1)))
    t = shape.table
    for col, w in zip(t.columns, widths):
        col.width = Inches(w)
    for ri, vals in enumerate([headers] + rows):
        t.rows[ri].height = Inches(row_h)
        for ci, v in enumerate(vals):
            c = t.cell(ri, ci)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(PURPLE if ri == 0 else (PALE if ri % 2 else WHITE))
            c.margin_left = c.margin_right = Inches(.10)
            c.margin_top = c.margin_bottom = Inches(.06)
            c.vertical_anchor = 3
            p = c.text_frame.paragraphs[0]
            p.text = str(v)
            for r in p.runs:
                r.font.name, r.font.size = "Arial", Pt(size)
                r.font.bold = ri == 0 or (bold_first and ci == 0)
                r.font.color.rgb = rgb(WHITE if ri == 0 else INK)


def flow(s, items, y=2.35, h=2.0):
    n = len(items)
    gap = .35
    width = (12.03 - gap * (n - 1)) / n
    for i, (head, body) in enumerate(items):
        x = .65 + i * (width + gap)
        rect(s, x, y, width, h, PALE)
        rect(s, x, y, width, .07, MAGENTA if i % 2 else PURPLE)
        text(s, head, x + .16, y + .25, width - .32, .6, 18, True, PURPLE)
        text(s, body, x + .16, y + .95, width - .32, h - 1.0, 15)
        if i < n - 1:
            text(s, "→", x + width + .02, y + h / 2 - .25, .32, .6, 23, True, MAGENTA)


def build():
    # 1 ---------------------------------------------------------------- título
    s = new("Detecção de vídeos gerados por IA", "CEUB • Trabalho de conclusão de curso",
            notes="Abertura. O estudo é um duelo de métodos sob a mesma régua: sinais espaciais contra espaciais mais temporais, "
                  "geradores abertos contra comerciais, modelo linear contra não linear.")
    text(s, "Sinais forenses explícitos\nsob mudança de gerador", .65, 2.1, 11.4, 1.5, 36, True, PURPLE)
    text(s, "Um duelo de métodos, com o mesmo protocolo para todos", .65, 4.05, 11.8, .6, 22)
    duel(s, "X · espacial", "Y · espacial + temporal", y=4.85, h=.5, size=16, x=.65, w=7.6)
    text(s, "Guilherme Monteiro\nDefesa • dezembro de 2026", .65, 5.75, 10, .7, 17, False, GRAY)

    # 2 ------------------------------------------------------- o duelo (visão)
    s = new("O estudo em uma imagem: quem vence quem?", "Visão geral",
            notes="Resumo do tom do trabalho. Cada duelo tem um critério declarado antes de olhar o teste; "
                  "o placar completo aparece perto do fim.")
    rows = [("1", "Espacial", "Espacial + temporal", "Os derivados temporais ajudam?"),
            ("2", "Famílias abertas", "Geradores comerciais", "O sinal vale fora do treino?"),
            ("3", "Modelo linear (Ridge)", "Modelos não lineares", "O resultado depende do classificador?")]
    for i, (n, a, b, q) in enumerate(rows):
        y = 1.75 + i * 1.5
        text(s, n, .65, y + .1, .5, .6, 34, True, MAGENTA)
        duel(s, a, b, y=y, h=.62, size=17, x=1.3, w=7.7)
        text(s, q, 9.35, y + .13, 3.4, .5, 17, True, PURPLE)
    text(s, "Mesmos vídeos, mesmas partições, mesma régua. Só muda o que está em disputa.", .65, 6.2, 12, .4, 17, False, GRAY)

    # 4 ------------------------------------------------------- pergunta
    s = new("Pergunta e hipótese", "Desenho do estudo",
            notes="Pergunta e hipótese congeladas antes de abrir o teste. Inconclusivo quando o IC contém zero: não é o mesmo que 'não ajuda'.")
    text(s, "Sinais explícitos, espaciais e temporais, detectam vídeos de geradores não vistos?",
         .65, 1.8, 12, 1.0, 26, True, PURPLE)
    duel(s, "X · só sinais espaciais", "Y · + derivados temporais", y=3.05)
    bullets(s, ["Hipótese: Y supera X em AUROC nas famílias abertas.",
                "Critério: IC 95% do ganho exclui zero. Se contém zero, é inconclusivo.",
                "Teste: famílias geradoras nunca vistas no treino."], y=3.9, step=.85, size=20)

    # 5 ------------------------------------------------------- método
    s = new("O método, de ponta a ponta", "Método",
            notes="Só o último bloco aprende. Regiões vêm do MediaPipe, pré-treinado e congelado. Os 609 atributos são fórmulas fixas. "
                  "O Ridge só pondera as colunas. O escore não é probabilidade.")
    flow(s, [("Vídeo", "Janela de 4 s\n20 quadros (5 Hz)"), ("Regiões", "Rosto, olhos, boca,\ncorpo, fundo\n(MediaPipe, congelado)"),
             ("Sinais", "609 atributos\nfórmulas fixas"), ("Modelo", "Ridge linear\nescore de 0 a 1,\nnão calibrado")], y=2.0, h=2.3)
    text(s, "Determinístico até o vetor. O único aprendizado é o peso de cada coluna.", .65, 4.85, 12, .5, 21, True, PURPLE)
    duel(s, "X · 1.425 colunas espaciais", "Y · 3.045 colunas (+ temporais)", y=5.6, h=.5, size=15)

    # 6 ------------------------------------------------------- dados
    s = new("Dados: DF26", "Dados", "DF26 (Shykula et al., 2026) • manifesto local",
            notes="Contagens do manifesto. A unidade de independência é scenario/clip_id: real e derivados do mesmo clipe ficam juntos. "
                  "2.691 arquivos não são 2.691 origens independentes. Os comerciais só avaliam.")
    for i, (n, label, col) in enumerate([("271", "reais", TEAL), ("2.420", "sintéticos", PURPLE)]):
        x = .65 + i * 3.4
        text(s, n, x, 1.9, 3.2, 1.0, 50, True, col)
        text(s, label, x, 2.95, 3.2, .5, 20, True)
    rect(s, 7.65, 1.9, .012, 1.65, LINE)
    text(s, "Abertas (treinam e testam)\nHunyuan 1.5 • LTX 2.3 • Wan 2.2", 7.95, 1.95, 4.8, .8, 17, True, PURPLE)
    text(s, "Comerciais (só avaliam)\nGrok Imagine • Kling 3.0 • Veo 3.1 • Wan 2.6", 7.95, 2.85, 4.8, .8, 17, True, MAGENTA)
    bullets(s, ["Fala à câmera: pronunciamentos e entrevistas.",
                "Unidade independente: o clipe de origem, não a pessoa.",
                "57 reais ficam reservados e entram em todos os testes."], y=4.0, step=.75, size=20)

    # 7 ---------------------------------------------------------------- protocolo
    s = new("Protocolo: a família avaliada nunca treina", "Protocolo", "F2 • contrato por fold",
            notes="Cada linha é um fold. Em fold aberto o treino tem os falsos das outras duas abertas. Em fold comercial, das três. "
                  "Os mesmos 57 reais reservados aparecem em todos os folds; por isso não são 7 testes independentes.")
    picture(s, FIG / "F2_protocolo.png", .9, 1.6, 11.5, 4.2)
    text(s, "7 folds, um por gerador   •   57 reais reservados em todos   •   origens de treino e teste disjuntas",
         .65, 5.95, 12, .4, 18, True, PURPLE)

    # 8 ---------------------------------------------------------------- regiões
    s = new("Onde medimos: regiões do rosto e do corpo", "Método", "MediaPipe (modelos pré-treinados, congelados) • revisão humana em 150/186 quadros",
            notes="MediaPipe localiza rosto, olhos e boca; é pré-treinado e não foi ajustado. Revisão humana parcial: 150 de 186 quadros; "
                  "face 115 verdadeiros positivos, 3 falsos positivos, 0 falsos negativos; Dice 0,9844; 0 trocas de identidade. Corpo não é instância confiável. "
                  "Quadro de exemplo (real) com as caixas persistidas.")
    picture(s, OUT / "assets/regioes.png", .65, 1.65, 7.6, 4.3)
    for k, (lab, col) in enumerate([("rosto", TEAL), ("olhos", "2679AD"), ("boca", "D14F58"), ("corpo", MAGENTA)]):
        rect(s, .75 + k * 1.9, 6.1, .18, .18, col)
        text(s, lab, 1.02 + k * 1.9, 6.05, 1.5, .3, 15)
    callout(s, 8.95, 1.65, 3.83, 1.3, "5 regiões", "rosto, olhos, boca, corpo e fundo", PURPLE)
    callout(s, 8.95, 3.1, 3.83, 1.3, "0 trocas", "de identidade na revisão humana", TEAL)
    callout(s, 8.95, 4.55, 3.83, 1.3, "Dice 0,98", "face, nos quadros revisados", MAGENTA)

    # 9 ------------------------------------------------------- sinais
    s = new("O que medimos: 609 atributos", "Método",
            notes="Três famílias do enunciado: texturais e de borda (LBP, Sobel, Laplaciano), espectrais (FFT) e fotométricas (cor e luminosidade). "
                  "Os espectrais fazem parte do braço espacial. Resíduo bilateral não é PRNU. Não há prova de violação física.")
    duel(s, "X · 285 espaciais por região", "Y · + 324 temporais por região", y=1.62)
    table(s, ["Família", "O que mede"],
          [["Textura e borda", "LBP, Sobel, Laplaciano, resíduo"],
           ["Espectro", "FFT: energia por faixa de frequência"],
           ["Fotometria", "Luminosidade, cor, contraste"],
           ["Temporal (só Y)", "Variação de cada sinal entre amostras (1ª e 2ª derivada)"]],
          [3.0, 9.0], y=2.35, row_h=.66, size=18, bold_first=True)
    text(s, "São medidas estatísticas de aparência. Não provam violação física.", .65, 6.0, 12, .4, 18, True, MAGENTA)

    # 11 ---------------------------------------------------------------- exemplo V1
    s = new("Um par real × falso, medido pelo modelo", "Exemplo",
            "V1 • Wan 2.2 (família fora do treino) • escore do Ridge, não probabilidade",
            notes="Mesma origem: um vídeo real e o seu derivado falso. Abaixo, o escore de cada braço. Aqui o braço espacial errou o falso "
                  "(0,40 abaixo do limiar 0,59) e o combinado acertou (0,79 acima de 0,64). É um exemplo, não uma prova: na média do Wan 2.2 o combinado ficou abaixo do espacial.")
    picture(s, FIG / "V1_par_Wan_2.2.png", .55, 1.55, 7.6, 4.95)
    callout(s, 8.95, 1.6, 3.83, 1.5, "X · espacial", "falso com escore 0,40, abaixo do limiar 0,59: erro", PURPLE)
    callout(s, 8.95, 3.25, 3.83, 1.5, "Y · + temporal", "falso com escore 0,79, acima do limiar 0,64: acerto", MAGENTA)
    callout(s, 8.95, 4.9, 3.83, 1.5, "Só um exemplo", "No Wan 2.2 inteiro, Y ficou abaixo de X (−0,018).", TEAL)

    # 12 ------------------------------------------------------- métricas
    s = new("Como medimos", "Métricas",
            notes="AUROC: probabilidade de um falso receber escore maior que um real. 0,5 é acaso. O ganho é a diferença de AUROC entre os braços, "
                  "pareada por origem, com IC bootstrap 95% (1.000 reamostragens, semente 26). O limiar vem só do treino (Youden). Detalhes já estão na apresentação parcial.")
    for i, (big, small, col) in enumerate([
            ("AUROC", "Chance de um falso receber escore maior que um real. 0,5 = acaso, 1 = perfeito.", PURPLE),
            ("Δ AUROC", "Y − X nos mesmos vídeos, com IC 95% por origem. IC com zero = inconclusivo.", MAGENTA),
            ("Limiar", "Escolhido só no treino. Mostra se o corte transfere de gerador.", TEAL)]):
        callout(s, .65 + i * 4.1, 1.9, 3.85, 2.3, big, small, col)
    text(s, "Controle Q: um modelo que só vê \"o que foi extraído\" mede o atalho de disponibilidade.", .65, 4.75, 12, .5, 19, True, PURPLE)
    text(s, "Sem valor-p, só estimativa e intervalo. Detalhes na apresentação parcial.", .65, 5.4, 12, .4, 16, False, GRAY)

    # 14 ------------------------------------------------------- R1
    s = figure_slide("Resultado 1: famílias abertas são separadas", "Resultados", "F5_auroc_por_fold.png",
                     [("0,81 a 0,86", "AUROC de X nas 3 abertas. Média 0,843.", PURPLE),
                      ("0,851", "AUROC média de Y. Muito próxima de X.", MAGENTA),
                      ("0,58", "Controle Q fica bem abaixo dos dois.", GRAY)],
                     "F5 • IC 95% por origem, condicional aos modelos ajustados",
                     "A família do teste nunca treinou e ainda assim é separada. Esse é o resultado principal. Q em 0,58 mostra que não é só atalho de disponibilidade.",
                     pair=("X · espacial", "Y · espacial + temporal"), fig_w=8.2)

    # 15 ------------------------------------------------------- R2 primário
    s = figure_slide("Resultado 2: o ganho temporal não aparece", "Endpoint primário", "F6_contraste_primario.png",
                     [("+0,008", "Δ AUROC médio de Y sobre X nas abertas.", PURPLE),
                      ("[−0,043; +0,055]", "IC 95% contém zero: inconclusivo.", MAGENTA),
                      ("Não é \"não ajuda\"", "Só não foi possível demonstrar com este modelo e esta amostra.", TEAL)],
                     "F6 • contraste predeclarado, IC 95% pareado por origem",
                     "Hunyuan +0,033, LTX +0,009, Wan 2.2 −0,018. Todos com IC cobrindo zero.", pair=("X · espacial", "Y · espacial + temporal"))

    # 16 ------------------------------------------------------- interno × externo
    s = figure_slide("Dentro do treino parecia ajudar; fora, não", "Interno × externo", "F13_interno_vs_externo.png",
                     [("+0,04 a +0,06", "Ganho temporal na validação interna (desenvolvimento).", PURPLE),
                      ("+0,008", "No teste externo, com o contraste predeclarado.", MAGENTA),
                      ("Por que importa", "Resultado interno não pode ser o principal. É exploratório.", TEAL)],
                     "F13 • protocolos e representações diferentes",
                     "É a razão de congelar o protocolo antes de abrir o teste.", pair=("Validação interna", "Teste externo"))

    # 17 ------------------------------------------------------- limiar
    s = figure_slide("Com o limiar do treino, o desempenho é moderado", "Limiar", "F7_curvas_roc.png",
                     [("TPR 0,41 × 0,24", "Falsos detectados a 5% de falsos alarmes (X × Y, média dos folds abertos).", PURPLE),
                      ("TNR 0,83 a 0,91", "Reais preservados nas abertas.", TEAL),
                      ("Escore ≠ probabilidade", "Calibração testada (Emenda 3). 57 reais dão resolução de 1/57.", MAGENTA)],
                     "F7 • curvas ROC • limiar de Youden calculado só no treino",
                     "TPR a 5% de falsos alarmes, média dos 3 folds abertos (T6): 0,406 no espacial e 0,242 no combinado.",
                     pair=("X · espacial", "Y · espacial + temporal"))

    # 18 ------------------------------------------------------- comerciais
    s = figure_slide("Abertos × comerciais: o sinal não vale igual", "Geradores comerciais", "F9_deslocamento_limiar.png",
                     [("0,696", "AUROC macro de X nos comerciais, contra 0,843 nas abertas.", PURPLE),
                      ("0,769", "AUROC macro de Y nos comerciais.", MAGENTA),
                      ("TPR 0,42 a 0,47", "Com o limiar do treino, TNR 0,86.", TEAL)],
                     "F9 • avaliação secundária e descritiva • Wan 2.6 é próximo do Wan 2.2 (já no treino)",
                     "Veo 0,857 e Wan 2.6 0,832 em X. Grok 0,584 e Kling 0,511 em X, perto do acaso.",
                     pair=("Abertas (fora do treino)", "Comerciais (nunca vistos)"))

    # 20 ------------------------------------------------------- Q
    s = figure_slide("Braços × controle: não é só atalho", "Controle de disponibilidade", "F10_controle_q.png",
                     [("Q 0,53 a 0,72", "AUROC do controle, que só vê o que foi extraído.", GRAY),
                      ("Abaixo dos braços", "X e Y ficam acima de Q nas 3 abertas.", PURPLE),
                      ("Mas não é zero", "Alguma informação vem da disponibilidade.", MAGENTA)],
                     "F10 • Q usa só frações de descritores finitos por região",
                     "Q acima de 0,5 indica algum atalho de extração; não explica sozinho o desempenho.")

    # 20b -------------------------------------------------- codificação
    s = figure_slide("O arquivo sozinho já separa real e falso", "Controle de codificação", "F16_codificacao_por_grupo.png",
                     [("Duração fixa", "Falsos abertos: 5,042 a 5,062 s. Reais: 5,000 a 5,015 s.", PURPLE),
                      ("bpp 0,04 × 0,14", "Falsos abertos têm cerca de 3 vezes menos bits por pixel.", MAGENTA),
                      ("16 fps e 30 fps", "Wan 2.2 é todo 16 fps; Wan 2.6, todo 30 fps.", TEAL)],
                     "F16 • metadados do arquivo (ffprobe) • Emenda 3, controle pós-hoc",
                     "Todos os vídeos são H.264 1280x720. Duração e nº de quadros são fixos por gerador. Descobrimos isso ao inspecionar os metadados, sem olhar escores, e o registramos na Emenda 3 antes de rodar as análises.",
                     pair=("Reais: 24, 25, 30 fps", "Falsos: um FPS por gerador"))

    s = figure_slide("Só com metadados, AUROC 1,000 nas abertas", "Controle de codificação", "F17_controle_metadados.png",
                     [("1,000", "AUROC só com FPS, duração e nº de quadros, nas 3 abertas.", PURPLE),
                      ("0,84 e 0,85", "AUROC dos braços de sinais nas mesmas abertas.", MAGENTA),
                      ("Não generaliza", "Nos comerciais o atalho se inverte (Veo, Wan 2.6).", TEAL)],
                     "F17 • controle pós-hoc • IC 95% por origem • sem nenhum descritor de sinal",
                     "Um modelo que nunca vê o rosto separa as famílias abertas melhor que os braços. Isso é um atalho do dataset, não prova de que os braços o usem.",
                     pair=("Só metadados do arquivo", "Sinais forenses (braços)"))

    s = figure_slide("Mesma codificação: os braços ainda separam", "Controle de codificação", "F18_auroc_por_codificacao.png",
                     [("0,89 a 1,00", "AUROC dentro de bpp parecido e de 24 fps (escores do treino).", PURPLE),
                      ("Evidência parcial", "Duração e nº de quadros continuam confundidos com a classe.", MAGENTA),
                      ("24 fps, comerciais", "O braço espacial cai a 0,51 a 0,63; o temporal sustenta 0,84 a 0,88 (RF e boosting).", TEAL)],
                     "F18 • escores fora da dobra do treino (sem reservados) • faixas definidas antes da análise",
                     "Estratos com menos de 10 vídeos em uma classe não são estimados. O controle definitivo é recodificar todos os vídeos.")

    s = figure_slide("Calibrar não resolve a transferência", "Calibração", "F19_confiabilidade_platt.png",
                     [("Ridge", "A probabilidade subestima os falsos (ECE 0,07 a 0,24).", PURPLE),
                      ("Boosting", "Brier 0,06 a 0,10 nos folds de 24 fps; 0,65 no Wan 2.2.", MAGENTA),
                      ("AUROC igual", "Calibrar muda a escala, não a ordenação nem o deslocamento.", TEAL)],
                     "F19 • calibrador Platt ajustado só no treino • braço combinado, Ridge",
                     "O deslocamento entre geradores é de distribuição dos escores, não uma remapeação monótona.",
                     pair=("Escore bruto", "Probabilidade (Platt)"))

    # 21 ------------------------------------------------------- linear x não linear
    s = figure_slide("Linear × não linear: o resultado depende do modelo?", "Sensibilidade (pós-hoc)", "F15_sensibilidade_delta.png",
                     [("Ridge, logística, RF", "Δ de +0,004 a +0,011 nas abertas, todos com IC com zero.", PURPLE),
                      ("Boosting", "Δ +0,077 [+0,020; +0,130]: separa X de Y.", MAGENTA),
                      ("Pós-hoc", "Ridge segue como resultado principal. Sem \"melhor modelo\".", TEAL)],
                     "F15 • Emenda 2 • descritivo, sem correção de multiplicidade",
                     "Hiperparâmetros escolhidos só por AUROC fora da dobra no treino. Reservados e comerciais nunca entraram na escolha.",
                     pair=("Linear (Ridge, logística)", "Não linear (RF, boosting)"))

    # 22 ------------------------------------------------------- por gerador
    s = figure_slide("Mas o boosting não ganha em todos os geradores", "Sensibilidade (pós-hoc)", "F14_sensibilidade_auroc.png",
                     [("0,92 a 0,98", "RF e boosting combinados em Hunyuan, LTX, Grok, Kling e Veo.", PURPLE),
                      ("Acompanha o FPS", "Vai bem nos de 24 fps; cai no Wan 2.2 (16 fps) e no Wan 2.6 (30 fps).", MAGENTA),
                      ("Limiar não transfere", "Boosting nos comerciais: TPR 0,146, TNR 0,965.", TEAL)],
                     "F14 • Emenda 2 • AUROC por fold e braço",
                     "O padrão por gerador é consistente com dependência de codificação (Emenda 3), mas não é prova.")

    # 22b ----------------------------------------------------- ensemble final
    s = figure_slide("Ensemble final: sobe o Ridge, não passa o boosting", "Modelo final", "F20_ensemble_final.png",
                     [("0,92 e 0,89", "AUROC médio do ensemble nas abertas e nos comerciais. Ridge: 0,85 e 0,77.", PURPLE),
                      ("Boosting 0,94", "Melhor membro nas abertas. Comerciais: 0,87 (ensemble 0,89).", MAGENTA),
                      ("Cai nos Wan", "Wan 2.2: 0,79. Wan 2.6: 0,72. Em p = 0,5, quase nenhum falso é detectado.", TEAL)],
                     "F20 • Emenda 4 • braço combinado • Platt ajustado só no treino de cada fold • sem IC",
                     "O ensemble é a média das probabilidades calibradas de Ridge, Random Forest e boosting. É pós-hoc: o Ridge segue como resultado principal. "
                     "O ensemble herda a dependência de codificação (FPS) vista na Emenda 3.",
                     pair=("Ridge sozinho (principal)", "Ensemble de 3 modelos (pós-hoc)"), fig_w=8.15)

    # 22c ----------------------------------------------------- modelo servido
    s = new("O modelo servido: demonstração ao vivo", "Modelo final", "Ensemble df26_ensemble_v1 • treinado em reais + Hunyuan, LTX e Wan 2.2 • sem limiar operacional validado",
            notes="Galeria pré-computada da página de demonstração. Os quatro comerciais nunca entraram no treino. Kling e Wan 2.6 são erros reais do modelo: "
                  "mostram que o escore não é uma garantia de autenticidade. Um vídeo novo leva cerca de 1 minuto para extrair os sinais.")
    duel(s, "Treino: reais + 3 geradores abertos", "Teste: comerciais nunca vistos", y=1.62)
    table(s, ["Exemplo", "Escore de falso", "Resultado"],
          [["Real (2 vídeos, vistos)", "0,04 e 0,001", "Certo: real"],
           ["Hunyuan e Wan 2.2 (vistos)", "0,94", "Certo: falso"],
           ["Veo 3.1 (não visto)", "0,98", "Certo: falso"],
           ["Grok Imagine (não visto)", "0,78", "Certo: falso"],
           ["Kling 3.0 (não visto)", "0,38", "Erra: chama de real"],
           ["Wan 2.6 (não visto)", "0,03", "Erra: chama de real"]],
          [5.0, 3.3, 3.8], y=2.35, row_h=.56, size=16, bold_first=True)

    # 23 ------------------------------------------------------- placar
    s = new("Placar dos duelos", "Síntese",
            notes="Cada linha é um duelo. O Ridge é o resultado principal; o boosting é pós-hoc e descritivo.")
    table(s, ["Duelo", "Resultado", "Leitura"],
          [["X × Y (abertas, Ridge)", "0,843 × 0,851  Δ +0,008", "Empate: IC contém zero"],
           ["Interno × externo", "+0,04 a +0,06 × +0,008", "O ganho interno não se repete"],
           ["Abertas × comerciais (X)", "0,843 × 0,696", "Heterogêneo: Grok e Kling perto do acaso"],
           ["Ridge × boosting (Δ abertas)", "+0,008 × +0,077", "Boosting separa; pós-hoc"],
           ["Braços × controle Q", "0,84 a 0,85 × 0,58", "Q mais baixo, mas não nulo"],
           ["Braços × metadados do arquivo", "0,85 × 1,000 (abertas)", "Atalho de codificação disponível"],
           ["Ridge × ensemble (abertas; comerc.)", "0,85; 0,77 × 0,92; 0,89", "Sobe, mas cai nos Wan"]],
          [4.1, 3.9, 4.1], y=1.7, row_h=.6, size=16, bold_first=True)

    # 24 ------------------------------------------------------- conclusão
    s = new("Conclusões", "Síntese",
            notes="Resposta à pergunta principal: em parte. O ensemble de classificadores (Emenda 4) é pós-hoc; a fusão regional por especialistas não foi avaliada no teste.")
    bullets(s, ["Sinais explícitos separam famílias abertas não vistas: AUROC 0,81 a 0,86 (Ridge).",
                "O ganho dos derivados temporais com o Ridge é inconclusivo (+0,008).",
                "Nos comerciais, o Ridge generaliza de forma heterogênea; Kling e Grok ficam perto do acaso.",
                "O ensemble final chega a 0,92 (abertas) e 0,89 (comerciais), mas cai nos Wan.",
                "Metadados do arquivo sozinhos separam as abertas (AUROC 1,000): atalho do dataset.",
                "O limiar não transfere e calibrar não resolve. Não é detector operacional."], y=1.75, step=.78, size=19)

    # 25 ------------------------------------------------------- limitações
    s = new("Limitações", "Limites",
            notes="Cada limite existe por uma razão. Calibração, perturbações e controles de movimento/FPS não têm código. A comparação com detectores profundos está fora do escopo deste TCC.")
    bullets(s, ["Independência por clipe e família, não por pessoa.",
                "Mesmos 57 reais em todos os folds: o IC é otimista.",
                "Só pessoas falando; sem testes de perturbação.",
                "Calibração não corrige o limiar entre geradores.",
                "Controle de codificação só com metadados; falta recodificar os vídeos.",
                "Modelo servido treinado em 3 geradores abertos: é demonstração, não validação."], y=1.8, step=.78, size=20)

    # 26 ------------------------------------------------------- próximos passos
    s = new("Próximos passos: incluir detectores comerciais", "Próximos passos",
            notes="O estudo mede sinais explícitos. Para englobar classificadores comerciais, o caminho é um benchmark pareado: mesmos vídeos, mesmas origens, "
                  "mesma régua. Detectores profundos e comerciais estão fora do escopo atual.")
    duel(s, "Hoje: sinais explícitos", "Próximo: detectores comerciais e profundos", y=1.62)
    bullets(s, ["Rodar detectores comerciais nos mesmos 2.691 vídeos e folds.",
                "Comparar com Ridge e boosting pela mesma AUROC e pelo mesmo limiar.",
                "Testar a combinação: sinais explícitos + escore do detector.",
                "Ver onde os dois erram em conjunto, e onde se complementam."], y=2.4, step=.95, size=20)

    # 27 ---------------------------------------------------- melhorar
    s = new("Próximos passos: como melhorar o método", "Próximos passos",
            notes="Prioridade: a recodificação controlada, porque decide se o desempenho vem do sinal do gerador ou do formato do arquivo. "
                  "O modelo servido já existe (ensemble salvo e servido); falta validar limiar e robustez.")
    table(s, ["Frente", "O que fazer"],
          [["Recodificação controlada", "Mesma duração, FPS e taxa de bits para todos; reextrair e reavaliar"],
           ["Robustez", "Perturbações: recompressão, redimensionamento, ruído"],
           ["Calibração por domínio", "Calibrar não bastou; testar adaptação ao gerador-alvo"],
           ["Mais geradores e domínios", "Treinar com comerciais; sair de pessoas falando"],
           ["Fusão regional por especialistas", "Avaliar no teste reservado (o ensemble atual é de classificadores)"],
           ["Limiar por domínio", "O modelo servido usa p = 0,5 sem validação; definir e validar um limiar"]],
          [3.9, 8.2], y=1.8, row_h=.74, size=17, bold_first=True)

    # 28 ------------------------------------------------------- fechamento
    s = new("O que levar daqui", "Fechamento",
            notes="Fechamento.")
    text(s, "Sinais explícitos têm valor real, mas limitado,\ne o limite aparece quando o gerador muda.",
         .65, 2.1, 12, 1.4, 30, True, PURPLE)
    rect(s, .65, 3.9, 1.05, .075, MAGENTA)
    text(s, "Contribuição: um protocolo auditável que mostra onde o método funciona, onde não funciona e o atalho de codificação que ele mesmo encontrou.",
         .65, 4.3, 11.8, .9, 22)
    text(s, "Obrigado • Perguntas?", .65, 5.7, 10, .5, 20, False, GRAY)

    out = OUT / "apresentacao_final.pptx"
    prs.save(out)
    print(out, COUNT[0], "slides")


if __name__ == "__main__":
    build()
