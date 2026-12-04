from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.libqsturng import qsturng


def _gerar_letras(medias_ordenadas, matriz_sig):
    trats = list(medias_ordenadas.index)
    k = len(trats)
    letras_lista = "abcdefghijklmnopqrstuvwxyz"

    grupos = []
    for i in range(k):
        grupo_atual = {i}
        for j in range(k):
            if i != j and not matriz_sig[i, j]:
                if all(not matriz_sig[j, m] for m in grupo_atual):
                    grupo_atual.add(j)
        if not any(grupo_atual.issubset(g) for g in grupos):
            grupos.append(grupo_atual)

    grupos.sort(key=lambda g: min(g))

    resultado_letras = {t: "" for t in trats}
    for idx_g, g in enumerate(grupos):
        letra = letras_lista[idx_g] if idx_g < len(letras_lista) else f"({idx_g})"
        for idx_t in g:
            resultado_letras[trats[idx_t]] += letra

    return pd.Series(resultado_letras)


def _scott_knott(medias_ordenadas, qm_res, gl_res, n_reps, alpha=0.05):
    trats = list(medias_ordenadas.index)
    vals = medias_ordenadas.values
    r_medio = stats.hmean(n_reps.loc[trats].values)
    grupos_finais = []

    def dividir(indices):
        k = len(indices)
        if k <= 1:
            grupos_finais.append(indices)
            return

        sub_vals = vals[indices]
        melhor_b0, melhor_corte = -1.0, -1

        for corte in range(1, k):
            g1, g2 = sub_vals[:corte], sub_vals[corte:]
            b0 = r_medio * (
                len(g1) * (np.mean(g1) - np.mean(sub_vals)) ** 2
                + len(g2) * (np.mean(g2) - np.mean(sub_vals)) ** 2
            )
            if b0 > melhor_b0:
                melhor_b0, melhor_corte = b0, corte

        sigma0_sq = (np.sum((sub_vals - np.mean(sub_vals)) ** 2) * r_medio + gl_res * qm_res) / (
            k + gl_res
        )
        lam = (np.pi / (2.0 * (np.pi - 2.0))) * (melhor_b0 / sigma0_sq)
        gl_chi = k / (np.pi - 2.0)
        p_val = 1.0 - stats.chi2.cdf(lam, df=gl_chi)

        if p_val < alpha:
            dividir(indices[:melhor_corte])
            dividir(indices[melhor_corte:])
        else:
            grupos_finais.append(indices)

    dividir(list(range(len(trats))))

    letras_lista = "abcdefghijklmnopqrstuvwxyz"
    resultado_letras = {}
    for idx_g, grupo in enumerate(grupos_finais):
        letra = letras_lista[idx_g] if idx_g < len(letras_lista) else f"({idx_g})"
        for idx_t in grupo:
            resultado_letras[trats[idx_t]] = letra

    return pd.Series(resultado_letras)


def _aplicar_teste(resumo, qm_res, gl_res, mcomp="tukey", alpha=0.05):
    trats = list(resumo.index)
    k = len(trats)
    medias = resumo["media"].values
    ns = resumo["n"].values
    metodo = mcomp.lower()

    if metodo == "sk":
        letras = _scott_knott(resumo["media"], qm_res, gl_res, resumo["n"], alpha=alpha)
    else:
        matriz_sig = np.zeros((k, k), dtype=bool)
        for i in range(k):
            for j in range(i + 1, k):
                dif = abs(medias[i] - medias[j])
                ep = np.sqrt(qm_res * 0.5 * (1.0 / ns[i] + 1.0 / ns[j]))
                p_dist = j - i + 1

                if metodo == "tukey":
                    dms = qsturng(1.0 - alpha, k, gl_res) * ep
                elif metodo == "lsd":
                    dms = stats.t.ppf(1.0 - alpha / 2.0, df=gl_res) * np.sqrt(
                        qm_res * (1.0 / ns[i] + 1.0 / ns[j])
                    )
                elif metodo == "duncan":
                    alpha_p = 1.0 - (1.0 - alpha) ** (p_dist - 1)
                    dms = qsturng(1.0 - alpha_p, p_dist, gl_res) * ep
                elif metodo == "snk":
                    dms = qsturng(1.0 - alpha, p_dist, gl_res) * ep
                else:
                    raise ValueError("mcomp deve ser 'tukey', 'lsd', 'duncan', 'snk' ou 'sk'")

                if dif > dms:
                    matriz_sig[i, j] = True
                    matriz_sig[j, i] = True

        letras = _gerar_letras(resumo["media"], matriz_sig)

    saida = resumo.reset_index()
    saida.columns = ["tratamento", "media", "desvio", "n"]
    saida["letra"] = saida["tratamento"].map(letras)
    return saida[["tratamento", "media", "desvio", "letra"]]


def _montar_tabela_simples(resumo, sig, qm_res, gl_res, mcomp, alpha):
    if not sig:
        saida = resumo.reset_index()
        saida.columns = ["tratamento", "media", "desvio", "n"]
        saida["letra"] = ""
        return saida[["tratamento", "media", "desvio", "letra"]]
    return _aplicar_teste(resumo, qm_res, gl_res, mcomp=mcomp, alpha=alpha)


def _p_valor_anova(anova_tabela, termos):
    alvo = set(termos)
    for idx in anova_tabela.index:
        limpo = idx.replace("C(", "").replace(")", "").replace(" ", "")
        if set(limpo.split(":")) == alvo:
            return anova_tabela.loc[idx, "Pr(>F)"]
    raise KeyError(f"Termo '{':'.join(termos)}' não encontrado na anova_tabela.")


def _desdobrar_2_fatores(dados, resp, fatores, qm_res, gl_res, mcomp, alpha):
    """Tabela única combinada para 2 fatores (ex: aA)."""
    fator_a, fator_b = fatores[0], fatores[1]
    letras_a = {}
    letras_b = {}

    for nivel_b, sub_dados in dados.groupby(fator_b, observed=False):
        resumo = (
            sub_dados.groupby(fator_a, observed=False)[resp]
            .agg(media="mean", desvio="std", n="count")
            .sort_values(by="media", ascending=False)
        )
        sq_desd = np.sum(resumo["n"] * (resumo["media"] - sub_dados[resp].mean()) ** 2)
        gl_desd = len(resumo) - 1
        p_desd = 1.0 - stats.f.cdf((sq_desd / gl_desd) / qm_res, gl_desd, gl_res)
        sig = p_desd < alpha

        df_comp = _montar_tabela_simples(resumo, sig, qm_res, gl_res, mcomp, alpha)
        for _, row in df_comp.iterrows():
            letra = row["letra"].lower() if sig else "a"
            letras_a[(row["tratamento"], nivel_b)] = letra

    for nivel_a, sub_dados in dados.groupby(fator_a, observed=False):
        resumo = (
            sub_dados.groupby(fator_b, observed=False)[resp]
            .agg(media="mean", desvio="std", n="count")
            .sort_values(by="media", ascending=False)
        )
        sq_desd = np.sum(resumo["n"] * (resumo["media"] - sub_dados[resp].mean()) ** 2)
        gl_desd = len(resumo) - 1
        p_desd = 1.0 - stats.f.cdf((sq_desd / gl_desd) / qm_res, gl_desd, gl_res)
        sig = p_desd < alpha

        df_comp = _montar_tabela_simples(resumo, sig, qm_res, gl_res, mcomp, alpha)
        for _, row in df_comp.iterrows():
            letra = row["letra"].upper() if sig else "A"
            letras_b[(nivel_a, row["tratamento"])] = letra

    tabela = (
        dados.groupby([fator_a, fator_b], observed=False)[resp]
        .agg(media="mean", desvio="std")
        .reset_index()
        .sort_values(by=[fator_b, "media"], ascending=[True, False])
        .reset_index(drop=True)
    )
    tabela["letra"] = [
        f"{letras_a[(r[fator_a], r[fator_b])]}{letras_b[(r[fator_a], r[fator_b])]}"
        for _, r in tabela.iterrows()
    ]
    return tabela[[fator_a, fator_b, "media", "desvio", "letra"]]


def _desdobrar_mais_de_2_fatores(dados, resp, fatores, qm_res, gl_res, mcomp, alpha):
    """Tabelas separadas por fatia quando N > 2 fatores (padrão AgroR::FAT3DIC)."""
    tabelas_separadas = {}

    for idx_alvo, fator_alvo in enumerate(fatores):
        fatores_fixos = [f for i, f in enumerate(fatores) if i != idx_alvo]

        for niveis_fixos, sub_dados in dados.groupby(fatores_fixos, observed=False):
            if not isinstance(niveis_fixos, tuple):
                niveis_fixos = (niveis_fixos,)

            resumo = (
                sub_dados.groupby(fator_alvo, observed=False)[resp]
                .agg(media="mean", desvio="std", n="count")
                .sort_values(by="media", ascending=False)
            )
            sq_desd = np.sum(resumo["n"] * (resumo["media"] - sub_dados[resp].mean()) ** 2)
            gl_desd = len(resumo) - 1
            p_desd = 1.0 - stats.f.cdf((sq_desd / gl_desd) / qm_res, gl_desd, gl_res)

            condicoes = ", ".join(f"{f}={v}" for f, v in zip(fatores_fixos, niveis_fixos))
            chave = f"{fator_alvo} dentro de ({condicoes})"

            tabelas_separadas[chave] = _montar_tabela_simples(
                resumo, p_desd < alpha, qm_res, gl_res, mcomp, alpha
            )

    return tabelas_separadas


def test_multiple_comparisons(dados, resp, trat, anova_tabela, mcomp="tukey", alpha=0.05):
    trats = [trat] if isinstance(trat, str) else list(trat)
    if len(trats) < 1:
        raise ValueError("trat deve conter pelo menos 1 fator.")

    idx_res = "Residual" if "Residual" in anova_tabela.index else "Residuals"
    qm_res = anova_tabela.loc[idx_res, "Mean Sq"]
    gl_res = int(anova_tabela.loc[idx_res, "Df"])

    # CASO 1: 1 Fator -> DataFrame direto
    if len(trats) == 1:
        fator = trats[0]
        resumo = (
            dados.groupby(fator, observed=False)[resp]
            .agg(media="mean", desvio="std", n="count")
            .sort_values(by="media", ascending=False)
        )
        sig = _p_valor_anova(anova_tabela, [fator]) < alpha
        return _montar_tabela_simples(resumo, sig, qm_res, gl_res, mcomp, alpha)

    # CASO 2: 2 ou mais fatores
    resultados = {}
    termos_cobertos = []

    for ordem in range(len(trats), 0, -1):
        for comb in combinations(trats, ordem):
            comb_set = set(comb)
            if any(comb_set.issubset(maior) for maior in termos_cobertos):
                continue

            p_val = _p_valor_anova(anova_tabela, comb)

            if ordem == 2:
                if p_val < alpha:
                    chave = " * ".join(comb)
                    resultados[chave] = _desdobrar_2_fatores(
                        dados, resp, list(comb), qm_res, gl_res, mcomp, alpha
                    )
                    termos_cobertos.append(comb_set)
            elif ordem > 2:
                if p_val < alpha:
                    separadas = _desdobrar_mais_de_2_fatores(
                        dados, resp, list(comb), qm_res, gl_res, mcomp, alpha
                    )
                    resultados.update(separadas)
                    termos_cobertos.append(comb_set)
            else:
                fator = comb[0]
                resumo = (
                    dados.groupby(fator, observed=False)[resp]
                    .agg(media="mean", desvio="std", n="count")
                    .sort_values(by="media", ascending=False)
                )
                resultados[fator] = _montar_tabela_simples(
                    resumo, p_val < alpha, qm_res, gl_res, mcomp, alpha
                )

    if len(resultados) == 1:
        return next(iter(resultados.values()))

    return resultados