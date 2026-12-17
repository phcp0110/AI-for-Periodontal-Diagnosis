# Previsão de Periodontite Apical

Código da dissertação de mestrado *Abordagem Estatística e Modelos de Machine Learning em saúde oral: estudo retrospetivo de Periodontite Apical* (Universidade do Minho).

## Conteúdo

| Ficheiro | Descrição |
|---|---|
| `tese_ml/analise_tese.py` | Análise completa: exploratória, correlações, bivariada, modelação e interpretação |
| `tese_ml/analise_dados.ipynb` | Caderno de trabalho com a análise inicial |
| `tese_ml/figuras_conceptuais.py` | Figuras explicativas do capítulo de Metodologia |
| `tese_ml/app.py` | Aplicação web (Streamlit) |
| `tese_ml/modelo_pa.pkl` | Modelo de regressão logística usado pela aplicação |

No `analise_tese.py`, a análise univariada está na secção 2, e a bivariada e as correlações de Spearman na secção 3.

## Executar a aplicação

Requer Python 3.11.

```bash
git clone https://github.com/phcp0110/AI-for-Periodontal-Diagnosis
cd AI-for-Periodontal-Diagnosis
pip install -r tese_ml/requirements.txt
streamlit run tese_ml/app.py
```

A aplicação abre no navegador, em `http://localhost:8501`.

## Executar a análise

Os dados clínicos não são disponibilizados. Sem eles, é possível ler o código da análise, mas não executá-lo.

## Aviso

A aplicação é um protótipo de investigação. Não foi validada para uso clínico e não substitui o julgamento do profissional de saúde.
