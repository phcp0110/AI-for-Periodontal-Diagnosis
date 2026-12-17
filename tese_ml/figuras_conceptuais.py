"""Figuras explicativas da Metodologia (esquemas e dados simulados para ilustração)."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from analise_tese import AZUL, CINZA, LARANJA, TINTA, VERDE, gravar_figura, eixos_com_virgula

CLARO = {AZUL: "#dceafb", LARANJA: "#fde4d8", VERDE: "#d5f4ee", CINZA: "#efefef"}


def tela(w, h, xlim, ylim):
    _, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(0, xlim), ylim=(0, ylim)); ax.axis("off")
    return ax


def caixa(ax, x, y, txt, w=2.2, h=0.8, cor=CINZA, fs=10, peso="normal"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=CLARO[cor], ec=cor, lw=1.3))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs, fontweight=peso)


def seta(ax, a, b, txt=None, dx=0):
    ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "color": CINZA, "lw": 1.3, "shrinkA": 0, "shrinkB": 1})
    if txt:
        ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2, txt, fontsize=9.5, ha="center", va="center",
                color=TINTA, bbox={"fc": "white", "ec": "none", "pad": 1})


def mini(ax, x, y, cor, e=0.3):
    for a, b in [((0, 1), (-1, 0)), ((0, 1), (1, 0)), ((-1, 0), (-1.5, -1)), ((-1, 0), (-.5, -1)),
                 ((1, 0), (.5, -1)), ((1, 0), (1.5, -1))]:
        ax.plot([x + a[0] * e, x + b[0] * e], [y + a[1] * e * 1.3, y + b[1] * e * 1.3], color=CINZA, lw=1.1, zorder=1)
    for a, m in [((0, 1), "o"), ((-1, 0), "o"), ((1, 0), "o"), ((-1.5, -1), "s"), ((-.5, -1), "s"), ((.5, -1), "s"), ((1.5, -1), "s")]:
        ax.plot(x + a[0] * e, y + a[1] * e * 1.3, m, color=cor, ms=8, zorder=2)


# Regressão logística
z = np.linspace(-6, 6, 300)
_, ax = plt.subplots(figsize=(7, 3.9))
ax.plot(z, 1 / (1 + np.exp(-z)), color=AZUL, lw=2.4)
ax.plot([-6, 0], [.5, .5], "--", color=CINZA, lw=1.1); ax.plot([0, 0], [0, .5], "--", color=CINZA, lw=1.1)
ax.plot(0, .5, "o", color=AZUL, ms=9, mec="white", mew=1.5)
ax.text(.35, .46, "z = 0  →  p = 0,5", fontsize=10.5)
ax.text(-5.8, .56, "p > 0,5: previsto com PA", fontsize=10); ax.text(-5.8, .41, "p ≤ 0,5: previsto sem PA", fontsize=10)
ax.set(xlabel=r"Combinação linear dos preditores, $z=\beta_0+\beta_1x_1+\dots+\beta_kx_k$",
       ylabel="Probabilidade de PA", xlim=(-6, 6), ylim=(0, 1.02))
eixos_com_virgula(ax); ax.set_xticks([-6, -4, -2, 0, 2, 4, 6], ["−6", "−4", "−2", "0", "2", "4", "6"])
gravar_figura("esquema_rl")

# Árvore de decisão
ax = tela(8, 4.2, 12, 6)
caixa(ax, 6, 5.3, "Fumador?", cor=AZUL, w=2.6); caixa(ax, 3, 3.2, "Carga de cárie ≥ 2?", cor=AZUL, w=3.4)
caixa(ax, 9, 3.2, "Idade > 40 anos?", cor=AZUL, w=3.2)
for x, t, c in [(1.4, "Sem PA", VERDE), (4.6, "Com PA", LARANJA), (7.4, "Sem PA", VERDE), (10.6, "Com PA", LARANJA)]:
    caixa(ax, x, .9, t, cor=c, w=1.9)
seta(ax, (5.4, 4.9), (3.4, 3.6), "Não"); seta(ax, (6.6, 4.9), (8.6, 3.6), "Sim")
for a, b, t in [(2.6, 1.5, "Não"), (3.4, 4.5, "Sim"), (8.6, 7.5, "Não"), (9.4, 10.5, "Sim")]:
    seta(ax, (a, 2.8), (b, 1.3), t)
for y, t in [(5.3, "nó raiz"), (3.2, "nós internos"), (.9, "folhas")]:
    ax.text(12.1, y, t, fontsize=10, color=CINZA, style="italic", va="center")
gravar_figura("esquema_dt")

# Random forest
ax = tela(8.4, 5, 12, 7.4)
caixa(ax, 6, 6.9, "Conjunto de treino", w=3.4)
for x, n, v, c in [(2, "1", "Com PA", LARANJA), (5, "2", "Sem PA", VERDE), (10, "B", "Com PA", LARANJA)]:
    caixa(ax, x, 5.3, f"Amostra bootstrap {n}", w=2.9, fs=9.5)
    seta(ax, (6, 6.5), (x, 5.7)); seta(ax, (x, 4.9), (x, 4.45)); mini(ax, x, 3.9, AZUL)
    seta(ax, (x, 3.3), (x, 2.75)); caixa(ax, x, 2.4, v, w=1.8, h=.65, cor=c); seta(ax, (x, 2.07), (6, 1.0))
for y in (5.3, 3.9, 2.4):
    ax.text(7.5, y, "···", fontsize=18, ha="center", va="center", color=CINZA)
caixa(ax, 6, .6, "Agregação das B árvores → classe prevista", w=6.4, cor=AZUL)
gravar_figura("esquema_rf")

# XGBoost
ax = tela(8.8, 3.9, 13, 5.6)
for i, (x, n) in enumerate([(1.9, "1"), (5.2, "2"), (10.6, "M")]):
    ax.text(x, 5.2, f"Árvore {n}", ha="center", fontsize=10.5); mini(ax, x, 4.1, AZUL)
    seta(ax, (x, 3.4), (x, 1.05))
for a, b in [(2.6, 4.5), (5.9, 7.4), (8.4, 9.9)]:
    seta(ax, (a, 4.1), (b, 4.1))
ax.text(3.55, 4.72, "erro\nresidual", ha="center", va="center", fontsize=9.5)
ax.text(6.65, 4.72, "erro\nresidual", ha="center", va="center", fontsize=9.5); ax.text(7.9, 4.1, "···", fontsize=18, ha="center", va="center", color=CINZA)
for x in (1.9, 5.2, 10.6):
    ax.text(x + .2, 2.2, "× η", fontsize=11, va="center")
caixa(ax, 6.25, .6, "Soma ponderada das M árvores → probabilidade de PA", w=10.5, h=.85, cor=AZUL)
gravar_figura("esquema_xgb")

# Holdout vs k-fold
_, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4.6), height_ratios=[1, 3.4])
for ax, yl in ((a1, 1.25), (a2, 5.4)):
    ax.set(xlim=(0, 10), ylim=(0, yl)); ax.axis("off")
def bloco(ax, x, y, w, cor, t, h=.8):
    ax.add_patch(Rectangle((x, y), w - .06, h, fc=CLARO[cor], ec=cor, lw=1.2)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=10)
a1.set_title("(a) Holdout", loc="left", fontsize=11); bloco(a1, 1.6, .2, 5.6, AZUL, "Treino (70 %)"); bloco(a1, 7.2, .2, 2.4, LARANJA, "Teste (30 %)")
a2.set_title("(b) Validação cruzada com k = 5", loc="left", fontsize=11)
for i in range(5):
    y = 4.4 - i
    a2.text(1.45, y + .4, f"Iteração {i + 1}", ha="right", va="center", fontsize=10)
    for j in range(5):
        bloco(a2, 1.6 + 1.6 * j, y, 1.6, LARANJA if i == j else AZUL, "Validação" if i == j else "Treino")
plt.tight_layout(); gravar_figura("holdout_kfold")

# Construção da curva ROC (dados simulados)
rng = np.random.default_rng(7)
neg, pos = rng.beta(2.3, 4, 4000), rng.beta(4, 2.6, 4000)
_, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
bins = np.linspace(0, 1, 41)
a1.hist(neg, bins, color=AZUL, alpha=.55, label="Sem PA"); a1.hist(pos, bins, color=LARANJA, alpha=.55, label="Com PA")
pts = [(.3, "A"), (.5, "B"), (.7, "C")]
topo = a1.get_ylim()[1]
for t, n in pts:
    a1.vlines(t, 0, topo, color=TINTA, ls="--", lw=1.2); a1.text(t, topo * 1.02, f"{n}: {t:.1f}".replace(".", ","), ha="center", fontsize=10)
a1.set(xlabel="Probabilidade prevista", ylabel="N.º de indivíduos (simulados)", xlim=(0, 1), ylim=(0, topo * 1.1)); a1.legend(loc="center right", bbox_to_anchor=(1.04, .72), fontsize=9.5)
g = np.linspace(0, 1, 400); fpr = np.array([(neg > t).mean() for t in g]); tpr = np.array([(pos > t).mean() for t in g])
a2.fill_between(fpr[::-1], tpr[::-1], color=CLARO[AZUL]); a2.plot(fpr, tpr, color=AZUL, lw=2.2); a2.plot([0, 1], [0, 1], "--", color=CINZA, lw=1.2)
for t, n in pts:
    p = ((neg > t).mean(), (pos > t).mean()); a2.plot(*p, "o", color=TINTA, ms=8, mec="white", mew=1.5); a2.text(p[0] + .035, p[1] - .06, n, fontsize=12)
a2.text(.58, .3, "AUC = área\nsob a curva", fontsize=10.5)
a2.set(xlabel="1 − especificidade", ylabel="Sensibilidade", xlim=(0, 1), ylim=(0, 1.01), aspect="equal"); eixos_com_virgula(a2)
a1.xaxis.set_major_formatter(a2.xaxis.get_major_formatter())
plt.tight_layout(); gravar_figura("construcao_roc")

# Matriz de confusão
ax = tela(7.4, 3.9, 11, 5.6)
ax.text(6.9, 5.35, "Classe prevista pelo modelo", ha="center", fontsize=11, fontweight="bold")
ax.text(4.95, 4.75, "Sem PA", ha="center", fontsize=10.5); ax.text(8.85, 4.75, "Com PA", ha="center", fontsize=10.5)
ax.text(.35, 2.3, "Classe real", rotation=90, va="center", ha="center", fontsize=11, fontweight="bold")
ax.text(1.8, 3.4, "Sem PA", ha="center", va="center", fontsize=10.5); ax.text(1.8, 1.2, "Com PA", ha="center", va="center", fontsize=10.5)
for x, y, t, c in [(4.95, 3.4, "Verdadeiro negativo (VN)\nsaudável bem classificado", VERDE), (8.85, 3.4, "Falso positivo (FP)\nerro do tipo I", LARANJA),
                   (4.95, 1.2, "Falso negativo (FN)\nerro do tipo II", LARANJA), (8.85, 1.2, "Verdadeiro positivo (VP)\ndoente bem classificado", VERDE)]:
    caixa(ax, x, y, t, w=3.75, h=2, cor=c, fs=10)
gravar_figura("matriz_confusao")
