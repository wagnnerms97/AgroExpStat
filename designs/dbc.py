import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols

from diagnostics.normality import normality_test
from diagnostics.homogeneity import homogeneity_test
from diagnostics.independence import independence_test
from posthoc import test_multiple_comparisons


def dbc(
    dados,
    trat,
    bloco,
    vars_resp,
    alpha_f=0.05,
    alpha_t=0.05,
    mcomp="tukey",
    dw_alternative="greater",
    ordenar=True,      #ordena por trat (estilo AgroR); False: mantém a ordem original
    verbose=True
):
    trats = [trat] if isinstance(trat, str) else list(trat)
    resps = [vars_resp] if isinstance(vars_resp, str) else list(vars_resp)

    # ---------- validações ----------
    if len(trats) < 1:
        raise ValueError("trat deve conter pelo menos 1 fator.")
    if bloco in trats:
        raise ValueError("'bloco' não pode estar em 'trat'.")
    faltando = [c for c in trats + [bloco] + resps if c not in dados.columns]
    if faltando:
        raise KeyError(f"Colunas não encontradas: {faltando}")
    if dw_alternative not in ("greater", "less", "two-sided"):
        raise ValueError("dw_alternative deve ser 'greater', 'less' ou 'two-sided'.")

    resultados_gerais = {}

    for resp in resps:
        df_sub = dados[trats + [bloco, resp]].dropna().reset_index(drop=True).copy()


        for c in trats + [bloco]:
            if isinstance(df_sub[c].dtype, pd.CategoricalDtype):
                df_sub[c] = df_sub[c].cat.remove_unused_categories()

        # correção do bug do scipy.bartlett com inteiros
        df_sub[resp] = df_sub[resp].astype(float)

        if ordenar:
            df_sub = df_sub.sort_values(by=trats + [bloco], kind="mergesort").reset_index(drop=True)

        # balanceamento
        contagem = df_sub.groupby(trats + [bloco]).size()
        if contagem.nunique() > 1 or len(contagem) < df_sub[trats].drop_duplicates().shape[0] * df_sub[bloco].nunique():
            print(f"[AVISO] '{resp}': delineamento desbalanceado (dados faltantes). "
                  "Tukey/Scott-Knott assumem repetições iguais.")

        if df_sub[bloco].nunique() < 2:
            raise ValueError("São necessários pelo menos 2 blocos.")

        # ---------- modelo ----------
        termos_trat = " * ".join(f"C(Q('{v}'))" for v in trats)
        formula = f"Q('{resp}') ~ C(Q('{bloco}')) + {termos_trat}"
        modelo = ols(formula, data=df_sub).fit()

        # typ=1: soma de quadrados sequencial (igual ao aov do R), bloco primeiro
        anova = sm.stats.anova_lm(modelo, typ=1)
        anova["mean_sq"] = anova["sum_sq"] / anova["df"]
        anova_completa = anova[["df", "sum_sq", "mean_sq", "F", "PR(>F)"]].copy()
        anova_completa.columns = ["Df", "Sum Sq", "Mean Sq", "F value", "Pr(>F)"]

        def limpar(idx):
            if idx == "Residual":
                return "Residuals"
            for v in [bloco] + trats:
                idx = idx.replace(f"C(Q('{v}'))", v)
            return idx

        anova_completa.index = [limpar(i) for i in anova_completa.index]

        ordem_linhas = (
            [bloco]
            + [i for i in anova_completa.index if i not in (bloco, "Residuals")]
            + ["Residuals"]
        )
        anova_completa = anova_completa.loc[ordem_linhas]

        qm_res = anova_completa.loc["Residuals", "Mean Sq"]
        media_geral = df_sub[resp].mean()
        cv = np.nan if np.isclose(media_geral, 0) else (np.sqrt(qm_res) / abs(media_geral)) * 100.0

        # ---------- diagnósticos e pós-teste ----------
        df_norm = normality_test(modelo.resid, alpha=alpha_f)
        df_res = df_sub.copy()
        df_res[resp] = modelo.resid.to_numpy()
        df_homog = homogeneity_test(df_res, resp, trats, alpha=alpha_f)
        df_indep = independence_test(modelo, alternative=dw_alternative, alpha=alpha_f)
        posthoc = test_multiple_comparisons(
            df_sub, resp, trats, anova_completa, mcomp=mcomp, alpha=alpha_t
        )

        resultados_gerais[resp] = {
            "modelo": modelo,
            "anova": anova_completa,
            "cv": cv,
            "normalidade": df_norm,
            "homogeneidade": df_homog,
            "independencia": df_indep,
            "posthoc": posthoc,
        }

        if verbose:
            print(f"\n{'='*65}\nVARIÁVEL RESPOSTA (DBC): {resp}\n{'='*65}")
            print("\n--- Normalidade dos Erros ---")
            print(df_norm.to_string(index=False))
            print("\n--- Homogeneidade de Variâncias ---")
            print(df_homog.to_string(index=False))
            print("\n--- Independência dos Erros ---")
            print(df_indep.to_string(index=False))
            print(f"\n--- ANOVA DBC (CV = {cv:.2f}%) ---")
            print(anova_completa.to_string(na_rep=""))

            if isinstance(posthoc, pd.DataFrame):
                titulo = " * ".join(trats)
                print(f"\n--- Teste de Médias ({mcomp.upper()}): {titulo} ---")
                print(posthoc.to_string(index=False))
            else:
                for titulo, df_med in posthoc.items():
                    print(f"\n--- Teste de Médias ({mcomp.upper()}): {titulo} ---")
                    print(df_med.to_string(index=False))

    return resultados_gerais