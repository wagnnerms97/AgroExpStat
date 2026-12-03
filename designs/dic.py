import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols

from diagnostics.normality import normality_test
from diagnostics.homogeneity import homogeneity_test
from diagnostics.independence import independence_test
from posthoc import test_multiple_comparisons


def dic(
    dados,
    trat,
    vars_resp,
    alpha_f=0.05,
    alpha_t=0.05,
    mcomp="tukey",
    dw_alternative="greater",
    verbose=True
):
    trats = [trat] if isinstance(trat, str) else list(trat)
    resps = [vars_resp] if isinstance(vars_resp, str) else list(vars_resp)

    if len(trats) < 1:
        raise ValueError("trat deve conter pelo menos 1 fator.")

    resultados_gerais = {}

    for resp in resps:
        df_sub = dados[trats + [resp]].dropna().copy()

        # 1. Modelo OLS e ANOVA completa (funciona para 1, 2, 3... N fatores)
        formula = f"{resp} ~ {' * '.join(f'C({v})' for v in trats)}"
        modelo = ols(formula, data=df_sub).fit()

        anova = sm.stats.anova_lm(modelo, typ=2)
        anova["mean_sq"] = anova["sum_sq"] / anova["df"]
        anova_completa = anova[["df", "sum_sq", "mean_sq", "F", "PR(>F)"]].copy()
        anova_completa.columns = ["Df", "Sum Sq", "Mean Sq", "F value", "Pr(>F)"]
        anova_completa.index = [
            "Residuals" if idx == "Residual" else idx.replace("C(", "").replace(")", "")
            for idx in anova_completa.index
        ]

        qm_res = anova_completa.loc["Residuals", "Mean Sq"]
        cv = (np.sqrt(qm_res) / df_sub[resp].mean()) * 100.0

        # 2. Pressupostos e Teste de Médias
        df_norm = normality_test(modelo.resid, alpha=alpha_f)
        df_homog = homogeneity_test(df_sub, resp, trats, alpha=alpha_f)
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
            "posthoc": posthoc
        }

        if verbose:
            print(f"\n{'='*65}\nVARIÁVEL RESPOSTA: {resp}\n{'='*65}")
            print("\n--- Normalidade dos Erros ---")
            print(df_norm.to_string(index=False))
            print("\n--- Homogeneidade de Variâncias ---")
            print(df_homog.to_string(index=False))
            print("\n--- Independência dos Erros ---")
            print(df_indep.to_string(index=False))
            print(f"\n--- ANOVA (CV = {cv:.2f}%) ---")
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