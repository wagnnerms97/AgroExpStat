import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.formula.api import ols
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors

def normality_test(residuals):
    def cvm_normtest_r(residuals):
        n = len(residuals)
        mu = np.mean(residuals)
        sigma = np.std(residuals, ddof=1)

        # 1. Estatística W idêntica ao R
        cvm_res = stats.cramervonmises(residuals, "norm", args=(mu, sigma))
        W = cvm_res.statistic

        # 2. Correção de Stephens (1986) usada no nortest::cvm.test
        WW = (1 + 0.5 / n) * W

        if WW < 0.0275:
            pval = 1 - np.exp(-13.953 + 775.5 * WW - 12542.61 * (WW ** 2))
        elif WW < 0.051:
            pval = 1 - np.exp(-5.903 + 179.546 * WW - 1515.29 * (WW ** 2))
        elif WW < 0.092:
            pval = np.exp(0.886 - 31.62 * WW + 10.897 * (WW ** 2))
        elif WW < 1.1:
            pval = np.exp(1.111 - 34.242 * WW + 12.832 * (WW ** 2))
        else:
            pval = 7.37e-10

        return W, pval
    # Normalidade
    # 1. Shapiro-Wilk
    sw_stat, sw_p = stats.shapiro(residuals)
    # 2. Lilliefors (Kolmogorov-Smirnov com média e variância estimadas)
    lillie_stat, lillie_p = lilliefors(residuals, dist="norm")

    # 3. Anderson-Darling (com p-valor direto no SciPy 1.17+)
    ad_res = stats.anderson(residuals, dist="norm", method="interpolate")
    ad_stat, ad_p = ad_res.statistic, ad_res.pvalue

    # 4. Cramér-von Mises
    mu, sigma = np.mean(residuals), np.std(residuals, ddof=1)
    cvm_res = stats.cramervonmises(residuals, "norm", args=(mu, sigma))
    cvm_stat, cvm_p = cvm_normtest_r(residuals)

    # 5. Pearson Chi-Square (equivalente ao nortest::pearson.test)
    n = len(residuals)
    n_classes = int(np.ceil(2 * (n ** (2 / 5))))
    quantis = stats.norm.ppf(np.linspace(0, 1, n_classes + 1))
    z_res = (residuals - mu) / sigma
    obs, _ = np.histogram(z_res, bins=quantis)
    esp = np.full(n_classes, n / n_classes)
    pearson_stat = np.sum((obs - esp) ** 2 / esp)
    pearson_p = 1 - stats.chi2.cdf(pearson_stat, df=n_classes - 3)

    normality_tests = pd.DataFrame({
        "test": [
            "Shapiro-Wilk",
            "Lilliefors (K-S)",
            "Anderson-Darling",
            "Pearson",
            "Cramer-von Mises"
        ],
        "statistic": [
            sw_stat,
            lillie_stat,
            ad_stat,
            pearson_stat,
            cvm_stat
        ],
        "p_value": [
            sw_p,
            lillie_p,
            ad_p,
            pearson_p,
            cvm_p
        ],
        "is_normal": [
            "Yes" if sw_p > 0.05 else "No",
            "Yes" if lillie_p > 0.05 else "No",
            "Yes" if ad_p > 0.05 else "No",
            "Yes" if pearson_p > 0.05 else "No",
            "Yes" if cvm_p > 0.05 else "No"
        ]
    })

    return normality_tests