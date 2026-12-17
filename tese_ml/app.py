"""App de apoio à decisão clínica para previsão de Periodontite Apical (PA).

Duas páginas: uma de apresentação e uma de previsão, navegadas por session_state.
"""

import numpy as np
import pandas as pd
import streamlit as st
import joblib
from pathlib import Path

AUC = 0.825
AUC_TXT = f"{AUC:.3f}".replace(".", ",")  # notação decimal portuguesa

# ── Configuração da página ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Predição de Periodontite Apical",
    page_icon="🦷",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Estilos ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
:root {
  --pa-primary: #0F6E7A;
  --pa-text: #14262B;
  --pa-muted: #5A6B70;
  --pa-surface: #F5F8F9;
  --pa-border: #DDE7E9;
}
.pa-hero {
  background: linear-gradient(135deg, #0F6E7A 0%, #14515C 100%);
  color: #fff;
  border-radius: 16px;
  padding: 2.5rem 2rem;
  text-align: center;
  margin-bottom: 1.75rem;
}
.pa-hero h1 { font-size: 2rem; margin: 0 0 .5rem; line-height: 1.2; }
.pa-hero p { margin: 0; opacity: .88; font-size: 1.02rem; line-height: 1.55; }
.pa-badge {
  display: inline-block; background: rgba(255,255,255,.16);
  border: 1px solid rgba(255,255,255,.28); border-radius: 999px;
  padding: .25rem .8rem; font-size: .78rem; letter-spacing: .04em;
  text-transform: uppercase; margin-bottom: .9rem;
}
.pa-card {
  background: var(--pa-surface); border: 1px solid var(--pa-border);
  border-radius: 12px; padding: 1.1rem 1rem; height: 100%;
}
.pa-card .pa-ico { font-size: 1.4rem; }
.pa-card h4 { margin: .4rem 0 .3rem; font-size: .95rem; color: var(--pa-text); }
.pa-card p { margin: 0; font-size: .85rem; color: var(--pa-muted); line-height: 1.45; }
.pa-step { display: flex; gap: .8rem; align-items: flex-start; margin-bottom: .9rem; }
.pa-step .pa-n {
  flex: 0 0 26px; height: 26px; border-radius: 50%; background: var(--pa-primary);
  color: #fff; font-size: .82rem; font-weight: 600;
  display: flex; align-items: center; justify-content: center;
}
.pa-step p { margin: .1rem 0 0; font-size: .9rem; color: var(--pa-text); line-height: 1.5; }
.pa-banner { border-radius: 12px; padding: 1.2rem 1.3rem; border-left: 5px solid; }
.pa-banner .pa-lbl { font-size: .78rem; letter-spacing: .06em; text-transform: uppercase; opacity: .85; }
.pa-banner .pa-val { font-size: 2.2rem; font-weight: 700; line-height: 1.1; margin: .15rem 0 .35rem; }
.pa-banner .pa-sub { font-size: .9rem; line-height: 1.5; margin: 0; opacity: .92; }
.pa-scale { margin: 1.1rem 0 .3rem; }
.pa-scale .pa-track {
  position: relative; height: 10px; border-radius: 999px;
  background: linear-gradient(90deg, #1B7F5A 0%, #1B7F5A 20%, #D9A93C 20%, #D9A93C 50%, #B3261E 50%, #B3261E 100%);
}
.pa-scale .pa-mark {
  position: absolute; top: -5px; width: 4px; height: 20px; border-radius: 2px;
  background: var(--pa-text); box-shadow: 0 0 0 2px #fff; transform: translateX(-2px);
}
.pa-scale .pa-ticks {
  position: relative; height: 1.1rem; font-size: .72rem;
  color: var(--pa-muted); margin-top: .35rem;
}
.pa-scale .pa-ticks span { position: absolute; transform: translateX(-50%); }
.pa-scale .pa-ticks span:first-child { transform: none; }
.pa-scale .pa-ticks span:last-child { transform: translateX(-100%); }
.pa-factor { display: flex; align-items: center; gap: .6rem; margin-bottom: .45rem; font-size: .86rem; }
.pa-factor .pa-name { flex: 0 0 52%; color: var(--pa-text); }
.pa-factor .pa-bar { flex: 1; height: 8px; background: var(--pa-surface); border-radius: 999px; position: relative; }
.pa-factor .pa-fill { position: absolute; top: 0; height: 8px; border-radius: 999px; }
.pa-disclaimer {
  border-left: 3px solid var(--pa-border); padding: .1rem 0 .1rem .8rem;
  color: var(--pa-muted); font-size: .8rem; line-height: 1.5;
}
</style>
""",
    unsafe_allow_html=True,
)


# ── Carregar modelo ─────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "modelo_pa.pkl")


model = load_model()

# ── Navegação ───────────────────────────────────────────────────────────────
if "pagina" not in st.session_state:
    st.session_state.pagina = "inicio"
if "previu" not in st.session_state:
    st.session_state.previu = False


def ir_para(pagina: str, *, limpar: bool = False):
    st.session_state.pagina = pagina
    if limpar:
        st.session_state.previu = False


def marcar_previsao():
    st.session_state.previu = True


# ── Interpretabilidade ──────────────────────────────────────────────────────
NOMES_LEGIVEIS = {
    "idade": "Idade",
    "numerodeTE": "Nº de tratamentos endodônticos",
    "numeroderaizesemboca": "Nº de raízes em boca",
    "numerodedentespresentes": "Nº de dentes presentes",
    "numerodedentesausentes": "Nº de dentes ausentes",
    "caries_ord": "Carga de cárie",
    "TE": "Tratamento endodôntico",
    "TE_Loc": "Localização do TE",
    "fumadores": "Fumador",
    "diabetes": "Diabetes",
    "hipertensão": "Hipertensão",
    "doencascardiovasculares": "Doença cardiovascular",
    "doençasmentaisecomportamentais": "Doenças mentais/comportamentais",
    "tipodoençascardiovasculares": "Tipo de doença cardiovascular",
}


CATEGORIAS_LEGIVEIS = {
    "yes": "sim",
    "sim": "sim",
    "não": "nenhuma",
    "without RFT": "nenhum",
    "posterior teeth": "só dentes posteriores",
    "anterior teeth": "só dentes anteriores",
    "hypertension": "hipertensão",
    "Stroke and myocardial infarction": "AVC / enfarte",
    "arrhythmia": "arritmia",
    "valvular prosthesis": "prótese valvular",
    "heart failure": "insuficiência cardíaca",
    "aneurysm": "aneurisma",
    "angina": "angina",
    "others": "outra",
}


def rotular(nome_bruto: str) -> str:
    """Converte 'cat__fumadores_yes' em 'Fumador: sim'."""
    nome = nome_bruto.split("__", 1)[-1]
    # Nomes mais longos primeiro, para "TE_Loc_..." não ser lido como "TE".
    for coluna in sorted(NOMES_LEGIVEIS, key=len, reverse=True):
        if nome == coluna:
            return NOMES_LEGIVEIS[coluna]
        if nome.startswith(coluna + "_"):
            categoria = nome[len(coluna) + 1:]
            return f"{NOMES_LEGIVEIS[coluna]}: {CATEGORIAS_LEGIVEIS.get(categoria, categoria)}"
    return nome


def contribuicoes(entrada: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    """Contribuição de cada variável para o log-odds desta previsão."""
    pre = model.named_steps["preprocessor"]
    clf = model.named_steps["classifier"]

    z = pre.transform(entrada)
    z = z.toarray() if hasattr(z, "toarray") else np.asarray(z)
    valores = z[0] * clf.coef_[0]

    df = pd.DataFrame(
        {"variavel": [rotular(f) for f in pre.get_feature_names_out()], "peso": valores}
    )
    df = df[df["peso"].abs() > 1e-6]
    return df.reindex(df["peso"].abs().sort_values(ascending=False).index).head(n)


def fora_do_treino(entrada: pd.DataFrame) -> list[str]:
    """Variáveis numéricas a mais de 3 desvios-padrão da média de treino."""
    pre = model.named_steps["preprocessor"]
    escalador = pre.named_transformers_["num"]
    colunas = pre.transformers_[0][2]

    avisos = []
    for coluna, media, desvio in zip(colunas, escalador.mean_, escalador.scale_):
        valor = entrada[coluna].iloc[0]
        if desvio > 0 and abs((valor - media) / desvio) > 3:
            avisos.append(
                f"**{NOMES_LEGIVEIS[coluna]}** = {valor:g} "
                f"(dados de treino: média {media:.1f}, desvio-padrão {desvio:.1f})"
            )
    return avisos


# ══════════════════════════════════════════════════════════════════════════
# PÁGINA INICIAL
# ══════════════════════════════════════════════════════════════════════════
def pagina_inicio():
    st.markdown(
        """
<div class="pa-hero">
<div class="pa-badge">Apoio à decisão clínica</div>
<h1>🦷 Previsão de Periodontite Apical</h1>
<p>Estime a probabilidade de um paciente apresentar Periodontite Apical<br>
a partir de 14 variáveis clínicas recolhidas em consulta.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("#### O que faz esta aplicação")
    st.markdown(
        "Esta ferramenta aplica um modelo de aprendizagem automática, treinado e validado "
        "no âmbito de um trabalho de investigação, a dados clínicos de um paciente individual. "
        "Em vez de uma resposta binária, devolve uma **probabilidade** e mostra **que fatores** "
        "mais contribuíram para esse resultado — permitindo ao clínico ponderar o peso relativo "
        "de cada característica do paciente."
    )

    st.write("")
    cartoes = [
        ("📋", "14 variáveis", "Idade, estado dentário, tratamentos endodônticos e comorbilidades."),
        ("📈", f"AUC = {AUC_TXT}", "Regressão logística com desempenho discriminativo bom."),
        ("🔎", "Resultado explicado", "Mostra os fatores que empurram o risco para cima ou para baixo."),
    ]
    for coluna, (icone, titulo, texto) in zip(st.columns(3), cartoes):
        with coluna:
            st.markdown(
                f'<div class="pa-card"><div class="pa-ico">{icone}</div>'
                f"<h4>{titulo}</h4><p>{texto}</p></div>",
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown("#### Como funciona")
    passos = [
        "Preencha os dados clínicos do paciente no formulário.",
        "O modelo calcula a probabilidade de Periodontite Apical.",
        "Analise o resultado e os fatores que mais pesaram na decisão.",
    ]
    html_passos = "".join(
        f'<div class="pa-step"><div class="pa-n">{i}</div><p>{texto}</p></div>'
        for i, texto in enumerate(passos, start=1)
    )
    st.markdown(html_passos, unsafe_allow_html=True)

    st.write("")
    st.button(
        "Iniciar previsão  →",
        type="primary",
        width="stretch",
        on_click=ir_para,
        args=("previsao",),
        kwargs={"limpar": True},
    )

    st.write("")
    st.markdown(
        '<div class="pa-disclaimer"><strong>Aviso.</strong> Os resultados destinam-se a apoio '
        "à decisão clínica e não substituem o julgamento do profissional de saúde, o exame "
        "clínico nem o diagnóstico radiográfico.</div>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════
# PÁGINA DE PREVISÃO
# ══════════════════════════════════════════════════════════════════════════
def pagina_previsao():
    st.button("←  Voltar ao início", type="tertiary", on_click=ir_para, args=("inicio",))
    st.title("Dados do paciente")
    st.caption("Preencha os campos e clique em **Prever**. Todos os campos são obrigatórios.")

    # ── Paciente ────────────────────────────────────────────────────────────
    with st.container(border=True):
        st.markdown("##### 👤 Paciente")
        c1, c2 = st.columns(2)
        idade = c1.number_input("Idade (anos)", min_value=0, max_value=120, value=50, step=1)
        fumadores = c2.selectbox(
            "Fumador", options=["no", "yes"], format_func=lambda x: "Não" if x == "no" else "Sim"
        )

    # ── Estado dentário ─────────────────────────────────────────────────────
    with st.container(border=True):
        st.markdown("##### 🦷 Estado dentário")
        c1, c2 = st.columns(2)
        numerodedentespresentes = c1.number_input(
            "Nº de dentes presentes", min_value=0, max_value=32, value=26, step=1
        )
        numerodedentesausentes = c2.number_input(
            "Nº de dentes ausentes", min_value=0, max_value=32, value=2, step=1
        )

        total_dentes = numerodedentespresentes + numerodedentesausentes
        if total_dentes > 32:
            st.warning(
                f"Presentes + ausentes = {total_dentes} dentes, acima do máximo "
                "anatómico de 32. Verifique os valores."
            )
        else:
            st.caption(f"Total: {total_dentes} dentes (presentes + ausentes).")

        c1, c2 = st.columns(2)
        numeroderaizesemboca = c1.number_input(
            "Nº de raízes em boca", min_value=0, max_value=32, value=0, step=1
        )
        caries_ord = c2.selectbox(
            "Carga de cárie",
            options=[0, 1, 2, 3],
            format_func=lambda x: {
                0: "0 cáries",
                1: "1 a 3 cáries",
                2: "4 a 7 cáries",
                3: "mais de 7 cáries",
            }[x],
        )

    # ── Tratamento endodôntico ──────────────────────────────────────────────
    with st.container(border=True):
        st.markdown("##### 🔧 Tratamento endodôntico (TE)")
        tem_te = st.radio(
            "O paciente tem tratamento endodôntico?",
            options=[False, True],
            format_func=lambda x: "Sim, um ou mais" if x else "Não, nenhum",
            horizontal=True,
            index=0,
        )

        if tem_te:
            TE = "1 or more RFT"
            c1, c2 = st.columns(2)
            numerodeTE = c1.number_input(
                "Nº de tratamentos endodônticos", min_value=1, max_value=13, value=1, step=1
            )
            TE_Loc = c2.selectbox(
                "Localização do TE",
                options=["posterior teeth", "anterior teeth", "anterior & posterior  teeth"],
                format_func=lambda x: {
                    "posterior teeth": "Dentes posteriores",
                    "anterior teeth": "Dentes anteriores",
                    "anterior & posterior  teeth": "Anteriores e posteriores",
                }[x],
            )
        else:
            TE, numerodeTE, TE_Loc = "without RFT", 0, "without RFT"
            st.caption("Nº de TE e localização são automaticamente definidos como ausentes.")

    # ── Comorbilidades ──────────────────────────────────────────────────────
    with st.container(border=True):
        st.markdown("##### 🩺 Comorbilidades")
        c1, c2 = st.columns(2)
        sim_nao = lambda x: "Não" if x == "no" else "Sim"
        diabetes = c1.selectbox("Diabetes", options=["no", "yes"], format_func=sim_nao)
        hipertensão = c2.selectbox("Hipertensão", options=["no", "yes"], format_func=sim_nao)

        c1, c2 = st.columns(2)
        doencascardiovasculares = c1.selectbox(
            "Doenças cardiovasculares", options=["no", "yes"], format_func=sim_nao
        )
        doençasmentaisecomportamentais = c2.selectbox(
            "Doenças mentais e comportamentais",
            options=["não", "sim"],
            format_func=lambda x: x.capitalize(),
        )

        if doencascardiovasculares == "yes":
            tipodoençascardiovasculares = st.selectbox(
                "Tipo de doença cardiovascular",
                options=[
                    "hypertension",
                    "Stroke and myocardial infarction",
                    "arrhythmia",
                    "valvular prosthesis",
                    "heart failure",
                    "aneurysm",
                    "angina",
                    "others",
                ],
                format_func=lambda x: {
                    "hypertension": "Hipertensão",
                    "Stroke and myocardial infarction": "AVC / enfarte do miocárdio",
                    "arrhythmia": "Arritmia",
                    "valvular prosthesis": "Prótese valvular",
                    "heart failure": "Insuficiência cardíaca",
                    "aneurysm": "Aneurisma",
                    "angina": "Angina",
                    "others": "Outra",
                }[x],
            )
        else:
            tipodoençascardiovasculares = "não"

    st.write("")
    st.button("🔍  Prever", type="primary", width="stretch", on_click=marcar_previsao)

    if not st.session_state.previu:
        return

    # ── Resultado ───────────────────────────────────────────────────────────
    entrada = pd.DataFrame(
        [
            {
                "idade": idade,
                "numerodeTE": numerodeTE,
                "numeroderaizesemboca": numeroderaizesemboca,
                "numerodedentespresentes": numerodedentespresentes,
                "numerodedentesausentes": numerodedentesausentes,
                "caries_ord": caries_ord,
                "TE": TE,
                "TE_Loc": TE_Loc,
                "fumadores": fumadores,
                "diabetes": diabetes,
                "hipertensão": hipertensão,
                "doencascardiovasculares": doencascardiovasculares,
                "doençasmentaisecomportamentais": doençasmentaisecomportamentais,
                "tipodoençascardiovasculares": tipodoençascardiovasculares,
            }
        ]
    )

    prob = float(model.predict_proba(entrada)[0][1])

    if prob < 0.20:
        nivel, cor, fundo = "Risco baixo", "#1B7F5A", "#E9F5EF"
        leitura = "A probabilidade estimada é baixa. O modelo não sugere Periodontite Apical."
    elif prob < 0.50:
        nivel, cor, fundo = "Risco moderado", "#8A5200", "#FDF3E3"
        leitura = "Probabilidade intermédia. Justifica-se avaliação clínica e radiográfica dirigida."
    else:
        nivel, cor, fundo = "Risco elevado", "#B3261E", "#FBECEB"
        leitura = "Probabilidade elevada. O modelo classifica este paciente como provável caso de PA."

    st.divider()
    st.subheader("Resultado")
    st.markdown(
        f'<div class="pa-banner" style="background:{fundo};border-color:{cor};color:{cor}">'
        f'<div class="pa-lbl">{nivel}</div>'
        f'<div class="pa-val">{f"{prob:.1%}".replace(".", ",")}</div>'
        f'<p class="pa-sub">{leitura}</p></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="pa-scale"><div class="pa-track">'
        f'<div class="pa-mark" style="left:{prob * 100:.1f}%"></div></div>'
        '<div class="pa-ticks"><span style="left:0">0%</span><span style="left:20%">20%</span>'
        '<span style="left:50%">50%</span><span style="left:100%">100%</span></div></div>',
        unsafe_allow_html=True,
    )

    avisos = fora_do_treino(entrada)
    if avisos:
        st.warning(
            "Valores fora do intervalo observado nos dados de treino — a previsão é uma "
            "extrapolação e deve ser lida com reserva:\n\n"
            + "\n".join(f"- {a}" for a in avisos)
        )

    # ── Fatores ─────────────────────────────────────────────────────────────
    st.markdown("##### Fatores que mais pesaram")
    st.caption(
        "Contribuição de cada variável para o log-odds desta previsão. "
        "Barras à direita aumentam o risco; à esquerda, reduzem-no."
    )

    fatores = contribuicoes(entrada)
    if fatores.empty:
        st.caption("Todas as variáveis estão próximas da média — nenhuma se destaca.")
    else:
        maximo = fatores["peso"].abs().max()
        linhas = []
        for _, linha in fatores.iterrows():
            largura = abs(linha["peso"]) / maximo * 50
            if linha["peso"] > 0:
                estilo = f"left:50%;width:{largura:.1f}%;background:#B3261E"
            else:
                estilo = f"right:50%;width:{largura:.1f}%;background:#1B7F5A"
            linhas.append(
                f'<div class="pa-factor"><div class="pa-name">{linha["variavel"]}</div>'
                f'<div class="pa-bar"><div class="pa-fill" style="{estilo}"></div></div></div>'
            )
        st.markdown("".join(linhas), unsafe_allow_html=True)

    with st.expander("Ver dados introduzidos"):
        # astype(str): a transposta junta inteiros e texto numa só coluna e o
        # Arrow não consegue serializar tipos mistos.
        resumo = entrada.T.astype(str)
        resumo.columns = ["Valor"]
        resumo.index = [NOMES_LEGIVEIS.get(i, i) for i in resumo.index]
        st.dataframe(resumo, width="stretch")

    st.write("")
    c1, c2 = st.columns(2)
    c1.button(
        "↺  Limpar resultado",
        width="stretch",
        on_click=ir_para,
        args=("previsao",),
        kwargs={"limpar": True},
    )
    c2.button("🏠  Voltar ao início", width="stretch", on_click=ir_para, args=("inicio",))

    st.write("")
    st.markdown(
        '<div class="pa-disclaimer">Resultado gerado por um modelo de regressão logística '
        f"com AUC = {AUC_TXT}. Destina-se a apoio à decisão clínica e não substitui o "
        "julgamento do profissional de saúde.</div>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════
if st.session_state.pagina == "inicio":
    pagina_inicio()
else:
    pagina_previsao()
