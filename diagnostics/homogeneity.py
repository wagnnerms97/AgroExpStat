import numpy as np
import pandas as pd
from scipy import stats

def homonegeity_test(df,resp,trat):
    dados = df.copy()
    # Agrupa a variável resposta (resp) em listas/arrays para cada nível do tratamento (trat)
    grupos = [grupo[resp].values for _, grupo in dados.groupby(trat)]

    # 1. Teste de Bartlett (sensível à normalidade - equivalente a bartlett.test() no R)
    bt_stat, bt_p = stats.bartlett(*grupos)

    # 2. Teste de Levene (robusto - equivalente a car::leveneTest(..., center=median) no R)
    lev_stat, lev_p = stats.levene(*grupos, center="median")

    # Montando a tabela no mesmo padrão dos testes de normalidade
    homogeneity_tests = pd.DataFrame({
        "test": ["Bartlett", "Levene"],
        "statistic": [bt_stat, lev_stat],
        "p_value": [bt_p, lev_p]
    })

    homogeneity_tests["is_homogeneous"] = np.where(homogeneity_tests["p_value"] > 0.05, "Yes", "No")

    return homogeneity_tests