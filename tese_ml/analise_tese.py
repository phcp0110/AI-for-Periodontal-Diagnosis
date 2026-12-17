"""Análise completa da dissertação: exploratória, bivariada, modelação e interpretação.

Reúne num único ficheiro o código do caderno analise_dados.ipynb e gera as tabelas
(LaTeX) e as figuras de resultados. Executar a partir da raiz do projeto:
    .venv/bin/python tese_ml/analise_tese.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RAIZ = Path(__file__).resolve().parent.parent
TESE = RAIZ / "tese/latest/tese-corrigida"
for pasta in ("tabelas", "images"):
    (TESE / pasta).mkdir(parents=True, exist_ok=True)
AZUL, LARANJA, VERDE, AMARELO = "#257de0", "#f47230", "#00b894", "#f2a600"
TINTA, CINZA = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": CINZA, "text.color": TINTA, "savefig.dpi": 300,
    "savefig.bbox": "tight", "legend.frameon": False,
})


def virgula(x, casas=3):
    """Formata um número com vírgula decimal, pronto para LaTeX."""
    return f"{x:.{casas}f}".replace("-", "$-$").replace(".", "{,}")


def curto(x):
    """Inteiros sem casas decimais; os restantes com uma."""
    return f"{x:.0f}" if x == int(x) else virgula(x, 1)


def valor_p(p):
    return "$<$0{,}001" if p < 0.001 else virgula(p)


def gravar_tabela(nome, linhas):
    (TESE / "tabelas" / f"{nome}.tex").write_text("\n".join(linhas) + "\n", encoding="utf-8")


def gravar_figura(nome):
    plt.savefig(TESE / "images" / f"{nome}.png")
    plt.close()


formato_virgula = plt.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))


def eixos_com_virgula(ax):
    ax.xaxis.set_major_formatter(formato_virgula)
    ax.yaxis.set_major_formatter(formato_virgula)


# -- 1. Dados --
df = pd.read_excel(RAIZ / "Dados/base_corrigida_30_04_25_lab.xlsx")
df["PA_bin"] = (df["PA"] == "1 or more AP").astype(int)
df["caries_ord"] = df["caries_cat"].map(
    {"0 caries": 0, "1 to 3 caries": 1, "4 to 7 caries": 2, "> 7 caries": 3})
sem_pa, com_pa = df[df["PA_bin"] == 0], df[df["PA_bin"] == 1]

QUANTITATIVAS = {
    "idade": "Idade (anos)", "numerodeTE": "N.º de TE", "numerodePA": "N.º de lesões apicais",
    "cargaendodontica": "Carga endodôntica", "numerodecaries": "N.º de cáries",
    "numeroderaizesemboca": "N.º de raízes em boca",
    "numerodedentespresentes": "N.º de dentes presentes",
    "numerodedentesausentes": "N.º de dentes ausentes",
}

# -- 2. Análise univariada das variáveis quantitativas --
descritivas, normalidade, outliers = [], [], []
for var, nome in QUANTITATIVAS.items():
    x = df[var]
    q1, q3 = x.quantile([0.25, 0.75])
    inf, sup = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    n_out = int(((x < inf) | (x > sup)).sum())
    w, p = stats.shapiro(x)
    descritivas.append(f"{nome} & {virgula(x.mean(), 2)} & {virgula(x.std(), 2)} & {x.median():.0f} & "
                       f"{q1:.0f}--{q3:.0f} & {x.min():.0f} & {x.max():.0f} \\\\")
    normalidade.append(f"{nome} & {virgula(w)} & {valor_p(p)} & {virgula(x.skew(), 2)} \\\\")
    outliers.append(f"{nome} & {virgula(inf, 1)} & {virgula(sup, 1)} & {n_out} & "
                    f"{virgula(100 * n_out / len(x), 2)} \\\\")
gravar_tabela("descritivas", descritivas)
gravar_tabela("normalidade", normalidade)
gravar_tabela("outliers", outliers)

fig, eixos = plt.subplots(4, 2, figsize=(9, 11))
for ax, (var, nome) in zip(eixos.flat, QUANTITATIVAS.items()):
    discreta = df[var].nunique() <= 30
    sns.histplot(df[var], ax=ax, color=AZUL, discrete=discreta, edgecolor="white",
                 stat="count", kde=True, kde_kws={"bw_adjust": 1.5, "cut": 0})
    ax.lines[0].set_color(TINTA)
    ax.set(xlabel=nome, ylabel="N.º de indivíduos")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
plt.tight_layout()
gravar_figura("histogramas")

fig, eixos = plt.subplots(2, 4, figsize=(11, 5.6))
for ax, (var, nome) in zip(eixos.flat, QUANTITATIVAS.items()):
    (teor, obs), (m, b, _) = stats.probplot(df[var])
    ax.plot(teor, obs, ".", color=AZUL, ms=4)
    ax.plot(teor, m * teor + b, color=TINTA, lw=1.2)
    ax.set_title(nome, fontsize=10)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
fig.supxlabel("Quantis teóricos da distribuição normal", fontsize=11)
fig.supylabel("Quantis observados", fontsize=11)
plt.tight_layout()
gravar_figura("qqplots")

# -- 3. Análise bivariada --
linhas = []
for var, nome in {**QUANTITATIVAS, "caries_ord": "Carga de cárie (ordinal)"}.items():
    a, b = sem_pa[var], com_pa[var]
    u, p = stats.mannwhitneyu(b, a)
    r_rb = 2 * u / (len(a) * len(b)) - 1  # correlação bisserial de postos
    resumo = [f"{curto(s.median())} ({curto(s.quantile(.25))}--{curto(s.quantile(.75))})" for s in (a, b)]
    linhas.append(f"{nome} & {resumo[0]} & {resumo[1]} & {u:.0f} & "
                  f"{valor_p(p)} & {virgula(r_rb)} \\\\")
gravar_tabela("bivariada_quant", linhas)

fig, eixos = plt.subplots(2, 4, figsize=(11, 6))
for ax, (var, nome) in zip(eixos.flat, QUANTITATIVAS.items()):
    caixas = ax.boxplot([sem_pa[var], com_pa[var]], widths=0.55, patch_artist=True,
                        tick_labels=["Sem PA", "Com PA"], medianprops={"color": TINTA, "lw": 1.6},
                        flierprops={"marker": ".", "ms": 4, "mec": CINZA})
    for caixa, cor in zip(caixas["boxes"], (AZUL, LARANJA)):
        caixa.set_facecolor(cor)
    ax.set_title(nome, fontsize=10)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
plt.tight_layout()
gravar_figura("boxplots_pa")

BINARIAS = {
    "genero": "Género (masculino)", "TE": "Tratamento endodôntico (TE)", "TEcomPA": "TE com PA",
    "semTEPA": "PA sem TE", "fumadores": "Fumador", "diabetes": "Diabetes",
    "hipertensão": "Hipertensão", "doencascardiovasculares": "Doenças cardiovasculares",
    "doençasinfeciosas": "Doenças infeciosas", "neoplasias": "Neoplasias",
    "doençasdosangueetranstornosimunitarios": "Doenças do sangue e imunitárias",
    "doençasendocrinasnutricionaisemetabolicas": "Doenças endócrinas e metabólicas",
    "doençasmentaisecomportamentais": "Doenças mentais e comportamentais",
    "doençasdosistemanervoso": "Doenças do sistema nervoso",
    "doençasdoaparelhorespiratório": "Doenças do aparelho respiratório",
    "doençasdoaparelhodigestivo": "Doenças do aparelho digestivo",
    "doençasdapeleetecidossubcutâneos": "Doenças da pele",
    "doençasdosistemaosteomuscularetecidoconjuntivo": "Doenças osteomusculares",
    "doençasdoaparelhogenitourinário": "Doenças do aparelho geniturinário",
    "anomaliascromossómicas": "Anomalias cromossómicas",
}
MEDICACAO = {
    "medicação": "Qualquer medicação", "antihipertensor": "Anti-hipertensor",
    "antidislipidémico": "Antidislipidémico", "antiagregante": "Antiagregante",
    "anticoagulantes": "Anticoagulante", "antiarritmia": "Antiarrítmico",
    "antidiabéticoOral": "Antidiabético oral", "insulina": "Insulina",
    "antiasmáticos": "Antiasmático", "antidepressivosansioliticos": "Antidepressivo/ansiolítico",
    "tiroide": "Medicação da tiroide", "protetorgástrico": "Protetor gástrico",
}


def testar_associacao(var):
    """Qui-quadrado de independência com V de Cramér; Fisher se houver esperados < 5 (2x2)."""
    t = pd.crosstab(df[var], df["PA_bin"])
    chi2, p, gl, esperados = stats.chi2_contingency(t)
    bruto = stats.chi2_contingency(t, correction=False)[0]
    v = np.sqrt(bruto / (len(df) * (min(t.shape) - 1)))
    exato = t.shape == (2, 2) and esperados.min() < 5
    return t, chi2, gl, (stats.fisher_exact(t)[1] if exato else p), v, exato


def linha_binaria(var, nome):
    t, chi2, _, p, v, exato = testar_associacao(var)
    presente = next(i for i in t.index if str(i) in ("M", "yes", "sim", "1 or more RFT"))
    ausente = next(i for i in t.index if i != presente)
    n = t.loc[presente].sum()
    return (f"{nome} & {n} ({virgula(100 * n / len(df), 2)}) & "
            f"{virgula(100 * t.loc[presente, 1] / n, 2)} & "
            f"{virgula(100 * t.loc[ausente, 1] / t.loc[ausente].sum(), 2)} & "
            f"{virgula(chi2, 2)} & {valor_p(p)}{'$^{F}$' if exato else ''} & {virgula(v)} \\\\")


gravar_tabela("bivariada_bin", [linha_binaria(*i) for i in BINARIAS.items()])
gravar_tabela("bivariada_med", [linha_binaria(*i) for i in MEDICACAO.items()])

POLITOMICAS = {
    "TE_Loc": ("Localização do TE", {
        "without RFT": "Sem TE", "posterior teeth": "Dentes posteriores",
        "anterior teeth": "Dentes anteriores", "anterior & posterior  teeth": "Ant. e posteriores"}),
    "PA_Loc": ("Localização da PA", {
        "without AP": "Sem PA", "posterior teeth": "Dentes posteriores",
        "anterior teeth": "Dentes anteriores", "anterior & posterior  teeth": "Ant. e posteriores"}),
    "tipodoençascardiovasculares": ("Tipo de DCV", {
        "não": "Sem doença", "hypertension": "Hipertensão isolada",
        "Stroke and myocardial infarction": "AVC ou enfarte", "arrhythmia": "Arritmia",
        "valvular prosthesis": "Prótese valvular", "heart failure": "Insuficiência cardíaca",
        "aneurysm": "Aneurisma", "others": "Outras", "angina": "Angina"}),
    "caries_cat": ("Carga de cárie", {
        "0 caries": "0 cáries", "1 to 3 caries": "1 a 3 cáries",
        "4 to 7 caries": "4 a 7 cáries", "> 7 caries": "Mais de 7 cáries"}),
}
linhas = []
for var, (nome, categorias) in POLITOMICAS.items():
    t, chi2, gl, p, v, _ = testar_associacao(var)
    linhas.append("\\midrule" if linhas else "")
    linhas.append(f"\\textbf{{{nome}}} & & & {virgula(chi2, 2)} ({gl}) & "
                  f"{valor_p(p)} & {virgula(v)} \\\\")
    for categoria, rotulo in categorias.items():
        n = t.loc[categoria].sum()
        linhas.append(f"\\quad {rotulo} & {n} ({virgula(100 * n / len(df), 2)}) & "
                      f"{virgula(100 * t.loc[categoria, 1] / n, 2)} & & & \\\\")
gravar_tabela("bivariada_poli", [x for x in linhas if x])

nomes_corr = list(QUANTITATIVAS.values()) + ["PA (0/1)"]
corr = df[list(QUANTITATIVAS) + ["PA_bin"]].corr(method="spearman")
corr.index = corr.columns = nomes_corr
fig, ax = plt.subplots(figsize=(8.2, 6.8))
divergente = sns.blend_palette([AZUL, "#f2f2f2", LARANJA], as_cmap=True)
sns.heatmap(corr, mask=np.triu(np.ones_like(corr, bool), 1), vmin=-1, vmax=1, cmap=divergente,
            annot=corr.map(lambda v: f"{v:.2f}".replace(".", ",")), fmt="", linewidths=1.5,
            annot_kws={"size": 9.5},
            cbar_kws={"label": "Coeficiente de Spearman (ρ)", "shrink": 0.8,
                      "format": formato_virgula, "ticks": [-1, -0.5, 0, 0.5, 1]})
plt.xticks(rotation=40, ha="right")
gravar_figura("spearman")

# -- 4. Modelação --
NUMERICAS = ["idade", "numerodeTE", "numeroderaizesemboca", "numerodedentespresentes",
             "numerodedentesausentes", "caries_ord"]
CATEGORICAS = ["TE", "fumadores", "diabetes", "hipertensão", "doencascardiovasculares",
               "doençasmentaisecomportamentais", "TE_Loc", "tipodoençascardiovasculares"]
X, y = df[NUMERICAS + CATEGORICAS], df["PA_bin"]
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)


def criar_pipeline(classificador, numericas=NUMERICAS, categoricas=CATEGORICAS, desconhecidas="error"):
    """Pré-processamento e classificador: os parâmetros só são ajustados no treino."""
    preprocessador = ColumnTransformer([
        ("num", StandardScaler(), numericas),
        ("cat", OneHotEncoder(drop="first", handle_unknown=desconhecidas), categoricas),
    ])
    return Pipeline([("preprocessor", preprocessador), ("classifier", clone(classificador))])


CLASSIFICADORES = {
    "RL": LogisticRegression(max_iter=1000),
    "DT": DecisionTreeClassifier(random_state=42),
    "RF": RandomForestClassifier(n_estimators=200, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=4,
                             random_state=42, eval_metric="logloss"),
}
CORES = {"RL": AZUL, "XGBoost": LARANJA, "RF": VERDE, "DT": AMARELO}
modelos = {nome: criar_pipeline(c).fit(X_treino, y_treino) for nome, c in CLASSIFICADORES.items()}
probs = {nome: m.predict_proba(X_teste)[:, 1] for nome, m in modelos.items()}


def avaliar(y_real, prob, limiar=0.5):
    pred = (prob > limiar).astype(int)  # um empate conta como "sem PA", tal como em predict()
    vn, fp, fn, vp = confusion_matrix(y_real, pred).ravel()
    return {"VN": vn, "FP": fp, "FN": fn, "VP": vp, "accuracy": accuracy_score(y_real, pred),
            "AUC": roc_auc_score(y_real, prob), "sensibilidade": vp / (vp + fn),
            "especificidade": vn / (vn + fp), "VPP": vp / (vp + fp), "VPN": vn / (vn + fn),
            "F1(1)": f1_score(y_real, pred), "F1(0)": f1_score(y_real, pred, pos_label=0),
            "erro I": fp / (vn + fp), "erro II": fn / (vp + fn)}


resultados = pd.DataFrame({nome: avaliar(y_teste, p) for nome, p in probs.items()}).T
print(resultados.round(3).to_string())

rng = np.random.default_rng(42)  # IC 95 % da AUC por bootstrap do conjunto de teste
y_arr = y_teste.to_numpy()
amostras = [rng.integers(0, len(y_arr), len(y_arr)) for _ in range(2000)]
for nome, p in probs.items():
    aucs = [roc_auc_score(y_arr[i], p[i]) for i in amostras]
    dif = [roc_auc_score(y_arr[i], probs["RL"][i]) - a for i, a in zip(amostras, aucs)]
    print(nome, "IC AUC", np.percentile(aucs, [2.5, 97.5]).round(3),
          "IC dif. face a RL", np.percentile(dif, [2.5, 97.5]).round(3))

# Verificações de robustez: validação cruzada em toda a amostra e exclusão dos ID repetidos
dobras = StratifiedKFold(10, shuffle=True, random_state=42)
unicos = df.drop_duplicates("ID")
Xa, Xb, ya, yb = train_test_split(unicos[X.columns], unicos["PA_bin"], test_size=0.3,
                                  random_state=42, stratify=unicos["PA_bin"])
for nome, c in CLASSIFICADORES.items():
    cv = cross_validate(criar_pipeline(c, desconhecidas="ignore"), X, y, cv=dobras,
                        scoring=["roc_auc", "accuracy"])
    m = criar_pipeline(c, desconhecidas="ignore").fit(Xa, ya)
    print(nome, "10-fold AUC %.3f (%.3f), accuracy %.3f (%.3f); sem ID repetidos AUC %.3f" % (
        cv["test_roc_auc"].mean(), cv["test_roc_auc"].std(), cv["test_accuracy"].mean(),
        cv["test_accuracy"].std(), roc_auc_score(yb, m.predict_proba(Xb)[:, 1])))


def desenhar_roc(nomes, ficheiro):
    _, ax = plt.subplots(figsize=(5.6, 5.2))
    for nome in nomes:
        fpr, tpr, _ = roc_curve(y_teste, probs[nome])
        auc = f"{resultados.loc[nome, 'AUC']:.3f}".replace(".", ",")
        ax.plot(fpr, tpr, color=CORES[nome], lw=2, label=f"{nome} (AUC = {auc})")
    ax.plot([0, 1], [0, 1], "--", color=CINZA, lw=1.2, label="Classificação aleatória")
    ax.set(xlabel="1 − especificidade (falsos positivos)",
           ylabel="Sensibilidade (verdadeiros positivos)", aspect="equal", xlim=(0, 1), ylim=(0, 1.01))
    eixos_com_virgula(ax)
    ax.legend(loc="lower right", fontsize=10)
    gravar_figura(ficheiro)


for nome, sufixo in {"RL": "rl", "DT": "dt", "RF": "rf", "XGBoost": "xgb"}.items():
    desenhar_roc([nome], f"curva_roc_{sufixo}")
desenhar_roc(["RL", "XGBoost", "RF", "DT"], "curvas_roc_todas")

_, ax = plt.subplots(figsize=(5.6, 5.2))
obs, prev = calibration_curve(y_teste, probs["RL"], n_bins=10, strategy="quantile")
ax.plot([0, 1], [0, 1], "--", color=CINZA, lw=1.2, label="Calibração perfeita")
ax.plot(prev, obs, "o-", color=AZUL, lw=2, ms=7, label="RL (decis de probabilidade)")
ax.set(xlabel="Probabilidade média prevista", ylabel="Proporção observada de PA",
       aspect="equal", xlim=(0, 1), ylim=(0, 1))
eixos_com_virgula(ax)
ax.legend(loc="upper left", fontsize=10)
gravar_figura("calibracao_rl")

# Limiar de Youden escolhido no treino (validação cruzada) e avaliado no teste
prob_cv = cross_val_predict(
    criar_pipeline(CLASSIFICADORES["RL"], desconhecidas="ignore"), X_treino, y_treino,
    cv=StratifiedKFold(10, shuffle=True, random_state=42), method="predict_proba")[:, 1]
fpr, tpr, limiares = roc_curve(y_treino, prob_cv)
youden = limiares[np.argmax(tpr - fpr)]
for limiar in (0.20, youden, 0.50):
    print(f"limiar {limiar:.3f}", {k: round(float(v), 3) for k, v in
                                   avaliar(y_teste, probs["RL"], limiar).items()})

# -- 5. Interpretação --
NOMES = {
    "num__idade": "Idade", "num__numerodeTE": "N.º de TE",
    "num__numeroderaizesemboca": "N.º de raízes em boca",
    "num__numerodedentespresentes": "N.º de dentes presentes",
    "num__numerodedentesausentes": "N.º de dentes ausentes",
    "num__caries_ord": "Carga de cárie (ordinal)", "cat__TE_without RFT": "Sem TE",
    "cat__fumadores_yes": "Fumador", "cat__diabetes_yes": "Diabetes",
    "cat__hipertensão_yes": "Hipertensão", "cat__doencascardiovasculares_yes": "Doença cardiovascular",
    "cat__doençasmentaisecomportamentais_sim": "Doenças mentais/comportamentais",
    "cat__TE_Loc_anterior teeth": "TE só em dentes anteriores",
    "cat__TE_Loc_posterior teeth": "TE só em dentes posteriores",
    "cat__TE_Loc_without RFT": "Sem TE (variável TE_Loc)",
    "cat__tipodoençascardiovasculares_não": "Tipo de DCV: sem doença",
}

# 5.1 Odds ratios do modelo final; erros-padrão pela matriz de informação de Fisher
rl = modelos["RL"]
Z = rl["preprocessor"].transform(X_treino)
Z = np.column_stack([np.ones(Z.shape[0]), Z.toarray() if hasattr(Z, "toarray") else Z])
p_treino = rl.predict_proba(X_treino)[:, 1]
informacao = Z.T @ (Z * (p_treino * (1 - p_treino))[:, None])
erro = np.sqrt(np.diag(np.linalg.pinv(informacao)))[1:]
beta = rl["classifier"].coef_[0]
odds = pd.DataFrame({"OR": np.exp(beta), "inf": np.exp(beta - 1.96 * erro),
                     "sup": np.exp(beta + 1.96 * erro), "p": 2 * stats.norm.sf(np.abs(beta / erro))},
                    index=rl["preprocessor"].get_feature_names_out())
print(odds.round(3).to_string())

sig = odds[(odds["p"] < 0.05) & (odds.index != "cat__TE_Loc_without RFT")].sort_values("OR")
_, ax = plt.subplots(figsize=(8, 4.2))
for i, (variavel, r) in enumerate(sig.iterrows()):
    cor = LARANJA if r["OR"] > 1 else AZUL
    ax.plot([r["inf"], r["sup"]], [i, i], color=cor, lw=2)
    ax.plot(r["OR"], i, "o", color=cor, ms=9, mec="white", mew=1.5)
    texto = f"{r['OR']:.3f} ({r['inf']:.3f}–{r['sup']:.3f})".replace(".", ",")
    ax.text(3.5, i, texto, va="center", fontsize=10)
ax.axvline(1, ls="--", color=CINZA, lw=1.2)
ax.set(xscale="log", xlim=(0.38, 3.4), yticks=range(len(sig)),
       yticklabels=[NOMES[v] for v in sig.index], xlabel="Odds ratio (escala logarítmica) e IC 95 %")
ax.set_xticks([0.5, 1, 2, 3], ["0,5", "1", "2", "3"])
ax.minorticks_off()
gravar_figura("forest_plot_logit")

# 5.2 Importância das variáveis nos modelos de conjunto (dez primeiras)
for nome in ("RF", "XGBoost"):
    m = modelos[nome]
    imp = pd.Series(m["classifier"].feature_importances_, m["preprocessor"].get_feature_names_out())
    print(nome, imp.rename(NOMES).sort_values(ascending=False).head(10).round(3).to_dict())

# 5.3 Modelo reduzido, sem as variáveis redundantes e sem penalização
num_red = [v for v in NUMERICAS if v != "numerodedentesausentes"]
cat_red = [v for v in CATEGORICAS if v not in ("TE", "tipodoençascardiovasculares")]
for escala in (StandardScaler(), "passthrough"):  # por desvio-padrão; por unidade
    ct = ColumnTransformer([
        ("num", escala, num_red),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_red),
    ]).set_output(transform="pandas")
    ajuste = sm.Logit(y_treino, sm.add_constant(ct.fit_transform(X_treino))).fit(disp=0)
    tabela = np.exp(ajuste.conf_int()).set_axis(["inf", "sup"], axis=1)
    tabela.insert(0, "OR", np.exp(ajuste.params))
    tabela["p"] = ajuste.pvalues
    print(tabela.round(3).to_string())
prob_red = criar_pipeline(CLASSIFICADORES["RL"], num_red, cat_red).fit(
    X_treino, y_treino).predict_proba(X_teste)[:, 1]
print("modelo reduzido", {k: round(float(v), 3) for k, v in avaliar(y_teste, prob_red).items()})
