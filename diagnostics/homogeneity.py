import numpy as np
import pandas as pd
from scipy import stats


def homogeneity_test(df, resp, trat, alpha=0.05):
    trats = [trat] if isinstance(trat, str) else list(trat)
    grupos = [grupo[resp].values for _, grupo in df.groupby(trat)]
    #grupos = [grupo[resp].to_numpy(dtype=float) for _, grupo in df.groupby(trats, observed=False)]

    # 1. Teste de Bartlett (bartlett.test do R)
    bt_stat, bt_p = stats.bartlett(*grupos)

    # 2. Teste de Levene centrado na mediana (car::leveneTest(..., center=median) do R)
    lev_stat, lev_p = stats.levene(*grupos, center="median")

    homogeneity_tests = pd.DataFrame({
        "test": ["Bartlett", "Levene"],
        "statistic": [bt_stat, lev_stat],
        "p_value": [bt_p, lev_p]
    })

    homogeneity_tests["is_homogeneous"] = np.where(homogeneity_tests["p_value"] > alpha, "Yes", "No")

    return homogeneity_tests