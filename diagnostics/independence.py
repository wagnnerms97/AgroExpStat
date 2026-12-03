import numpy as np
import pandas as pd
from scipy import integrate
from statsmodels.stats.stattools import durbin_watson

def dw_test(model, alternative="greater"):
    """
    Calcula o teste de Durbin-Watson para independência dos erros,
    idêntico ao lmtest::dwtest (usado no AgroR).

    Parâmetros:
    - model: modelo ajustado do statsmodels (ols(...).fit())
    - alternative:
        "greater"   -> Padrão do AgroR / lmtest::dwtest (retorna 0.192447 no seu exemplo)
        "less"      -> Cauda oposta (retorna 0.807553 no seu exemplo)
        "two-sided" -> Teste bilateral: 2 * min(p_1, p_2) (retorna 0.384895 no seu exemplo)
    """
    residuals = np.asarray(model.resid)
    dw_stat = durbin_watson(residuals)
    X = np.asarray(model.model.exog)
    n, k = X.shape

    # Base ortonormal do complemento ortogonal de X (idêntico ao lmtest::dwtest no R)
    Q, _ = np.linalg.qr(X, mode="complete")
    Q2 = Q[:, k:]  # Dimensão (n, n - k)

    # Matriz de diferenças de primeira ordem A = D^T D
    D = np.diff(np.eye(n), n=1, axis=0)
    A = D.T @ D

    # Autovalores exatos no subespaço dos resíduos
    eigvals = np.linalg.eigvalsh(Q2.T @ A @ Q2)
    lam = eigvals - dw_stat

    def integrando(u):
        theta = 0.5 * np.sum(np.arctan(lam * u))
        rho = np.prod((1.0 + (lam * u) ** 2) ** 0.25)
        return np.sin(theta) / (u * rho)

    integral, _ = integrate.quad(integrando, 0, np.inf, limit=200)
    p_left = 0.5 + (integral / np.pi)   # P(DW <= dw_stat) = 0.807553
    p_right = 1.0 - p_left              # P(DW >= dw_stat) = 0.192447

    if alternative == "greater":
        # Bate exatamente com dwtest(b) do AgroR
        dw_p = p_right
    elif alternative == "less":
        dw_p = p_left
    elif alternative == "two-sided":
        # Teste bilateral (detecta autocorrelação positiva OU negativa)
        dw_p = 2.0 * min(p_left, p_right)
    else:
        raise ValueError("alternative deve ser 'greater', 'less' ou 'two-sided'")

    return pd.DataFrame({
        "test": [f"Durbin-Watson ({alternative})"],
        "statistic": [dw_stat],
        "p_value": [dw_p],
        "is_independent": ["Yes" if dw_p > 0.05 else "No"]
    })

def independence_test(model, alternative="greater"):
    durbin = dw_test(model,alternative)
    return pd.DataFrame(durbin)