import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import lilliefors


def ad_normtest(residuals):
    """Replica nortest::ad.test(residuals) do R (Stephens, 1986)."""
    n = len(residuals)
    A = stats.anderson(residuals, dist="norm", method="interpolate").statistic
    AA = A * (1.0 + 0.75 / n + 2.25 / (n ** 2))

    if AA < 0.2:
        pval = 1.0 - np.exp(-13.436 + 101.14 * AA - 223.73 * (AA ** 2))
    elif AA < 0.34:
        pval = 1.0 - np.exp(-8.318 + 42.796 * AA - 59.938 * (AA ** 2))
    elif AA < 0.6:
        pval = np.exp(0.9177 - 4.279 * AA - 1.38 * (AA ** 2))
    elif AA < 10.0:
        pval = np.exp(1.2937 - 5.709 * AA + 0.0186 * (AA ** 2))
    else:
        pval = 3.7e-24

    return A, pval


def cvm_normtest(residuals):
    """Replica nortest::cvm.test(residuals) do R (Stephens, 1986)."""
    n = len(residuals)
    mu = np.mean(residuals)
    sigma = np.std(residuals, ddof=1)
    W = stats.cramervonmises(residuals, "norm", args=(mu, sigma)).statistic
    WW = (1.0 + 0.5 / n) * W

    if WW < 0.0275:
        pval = 1.0 - np.exp(-13.953 + 775.5 * WW - 12542.61 * (WW ** 2))
    elif WW < 0.051:
        pval = 1.0 - np.exp(-5.903 + 179.546 * WW - 1515.29 * (WW ** 2))
    elif WW < 0.092:
        pval = np.exp(0.886 - 31.62 * WW + 10.897 * (WW ** 2))
    elif WW < 1.1:
        pval = np.exp(1.111 - 34.242 * WW + 12.832 * (WW ** 2))
    else:
        pval = 7.37e-10

    return W, pval


def sf_normtest(residuals):
    """Replica nortest::sf.test(residuals) do R (Royston, 1993)."""
    x = np.sort(np.asarray(residuals))
    n = len(x)
    # Posições de Blom (a = 3/8) idênticas ao ppoints(n, a = 3/8) do R
    p = (np.arange(1, n + 1) - 0.375) / (n + 0.25)
    y = stats.norm.ppf(p)

    # Estatística W' = (sum(y * x))^2 / (sum(y^2) * sum((x - mean(x))^2))
    W = (np.sum(y * x) ** 2) / (np.sum(y ** 2) * np.sum((x - np.mean(x)) ** 2))

    # Aproximação do p-valor de Royston (1993) usada no nortest::sf.test
    u = np.log(n)
    v = np.log(u)
    mu = -1.2725 + 1.0521 * (v - u)
    sig = 1.0308 - 0.26758 * (v + 2.0 / u)
    z = (np.log(1.0 - W) - mu) / sig
    pval = 1.0 - stats.norm.cdf(z)

    return W, pval


def normality_test(residuals, alpha=0.05):
    residuals = np.asarray(residuals)
    n = len(residuals)
    mu = np.mean(residuals)
    sigma = np.std(residuals, ddof=1)

    # 1. Shapiro-Wilk
    sw_stat, sw_p = stats.shapiro(residuals)

    # 2. Lilliefors (K-S)
    lillie_stat, lillie_p = lilliefors(residuals, dist="norm")

    # 3. Anderson-Darling
    ad_stat, ad_p = ad_normtest(residuals)

    # 4. Pearson Chi-Square
    n_classes = int(np.ceil(2 * (n ** (2 / 5))))
    quantis = stats.norm.ppf(np.linspace(0, 1, n_classes + 1))
    obs, _ = np.histogram((residuals - mu) / sigma, bins=quantis)
    esp = np.full(n_classes, n / n_classes)
    pearson_stat = np.sum((obs - esp) ** 2 / esp)
    pearson_p = 1.0 - stats.chi2.cdf(pearson_stat, df=n_classes - 3)

    # 5. Cramér-von Mises
    cvm_stat, cvm_p = cvm_normtest(residuals)

    # 6. Shapiro-Francia
    sf_stat, sf_p = sf_normtest(residuals)

    normality_tests = pd.DataFrame({
        "test": [
            "Shapiro-Wilk",
            "Lilliefors (K-S)",
            "Anderson-Darling",
            "Pearson",
            "Cramer-von Mises",
            "Shapiro-Francia"
        ],
        "statistic": [
            sw_stat,
            lillie_stat,
            ad_stat,
            pearson_stat,
            cvm_stat,
            sf_stat
        ],
        "p_value": [
            sw_p,
            lillie_p,
            ad_p,
            pearson_p,
            cvm_p,
            sf_p
        ]
    })

    normality_tests["is_normal"] = np.where(normality_tests["p_value"] > alpha, "Yes", "No")

    return normality_tests