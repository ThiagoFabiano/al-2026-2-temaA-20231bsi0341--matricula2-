# [IA] Claude (Claude Opus 5.5) - 2026-12-04 - Etapa 8: sazonalidade (G² e matriz anual), cadeia de 2ª ordem em 16 estados com BIC, comparação entre municípios elegíveis
"""Etapa 8. A dinâmica é a mesma em toda parte e em todo tempo?

(a) Sazonalidade, ES agregado: P_A (transições que começam nas SE 1-26) e P_B
    (SE 27 em diante); teste de homogeneidade pela razão de verossimilhança
    G² = 2 sum_s sum_ij n^s_ij ln(p^s_ij / p_ij), com gl = sum_i (c_i - 1),
    conferido por uma segunda implementação (scipy.stats.chi2_contingency com
    lambda_="log-likelihood", linha a linha); matriz anual A = P_A^26 P_B^26.
(b) Ordem, Serra: cadeia de 2ª ordem como cadeia de 1ª ordem em 16 estados
    (X_t-1, X_t), só com transições (i, j) -> (j, k); BIC das ordens 1 e 2 nas
    mesmas trincas; distribuição estacionária de 16 estados e sua marginal em X_t.
(c) Municípios: pi_4, |lambda_2| e m_14 de todos os elegíveis; pi_4 × população
    do Censo 2022 (IBGE) e os dez maiores pi_4.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import etapa1 as e1
from src import etapa2 as e2
from src import markov as mk
from src.download import GEOCODE_SERRA
from src.download_censo import ARQ_CENSO, carregar_populacao

RAIZ = Path(__file__).resolve().parent.parent
DIR_TABELAS = RAIZ / "results" / "tabelas"
ARQ_SAZONAL = DIR_TABELAS / "e8_sazonalidade.csv"
ARQ_PI_SAZONAL = DIR_TABELAS / "e8_pi_sazonal.csv"
ARQ_ORDEM = DIR_TABELAS / "e8_ordem_bic.csv"
ARQ_PI_ORDEM = DIR_TABELAS / "e8_pi_ordem2.csv"
ARQ_P16 = DIR_TABELAS / "e8_P16_serra.csv"
ARQ_MUNICIPIOS = DIR_TABELAS / "e8_municipios.csv"
ARQ_TOP10 = DIR_TABELAS / "e8_top10_pi4.csv"
ARQ_VERIFICACAO = DIR_TABELAS / "e8_verificacao.csv"
FIG_MUNICIPIOS = RAIZ / "results" / "figuras" / "e8_pi4_populacao.png"

SE_FIM_A = 26
PASSOS_SEMESTRE = 26
NIVEL_ALTO = 4
ALFA = 0.05
TOL_G2 = 1e-8
TOL_ESTOCASTICA = 1e-12
CASAS = 6
N = len(e1.NIVEIS)


def semestre_A(se):
    return se % 100 <= SE_FIM_A


def semestre_B(se):
    return se % 100 > SE_FIM_A


# ---------------------------------------------------------------------------
# (a) Sazonalidade
# ---------------------------------------------------------------------------

def contagens_semestrais(geocodes, dir_raw=e1.DIR_RAW):
    """C_A e C_B do ES: soma, município a município, das transições que começam em cada semestre."""
    C_A = np.zeros((N, N), dtype=int)
    C_B = np.zeros((N, N), dtype=int)
    for g in geocodes:
        serie = e1.carregar_serie(g, dir_raw)
        semanas, niveis = serie["SE"].to_numpy(), serie["nivel"].to_numpy()
        C_A += mk.contar_transicoes(semanas, niveis, incluir_inicio=semestre_A)
        C_B += mk.contar_transicoes(semanas, niveis, incluir_inicio=semestre_B)
    return C_A, C_B


def g2_homogeneidade(contagens):
    """G² = 2 sum_s sum_ij n^s_ij ln(p^s_ij / p_ij) e gl = (S - 1) sum_i (c_i - 1).

    p_ij vem da matriz agregada (soma dos grupos) e c_i é o número de entradas
    positivas da linha i da agregada. Termos com n^s_ij = 0 valem zero.
    """
    contagens = [np.asarray(C, dtype=float) for C in contagens]
    agregada = sum(contagens)
    P = mk.estimar_P(agregada)
    g2 = 0.0
    for C in contagens:
        Ps = mk.estimar_P(C)
        positivos = C > 0
        g2 += 2 * float((C[positivos] * np.log(Ps[positivos] / P[positivos])).sum())
    c = (agregada > 0).sum(axis=1)
    gl = int((len(contagens) - 1) * (c - 1).sum())
    return g2, gl


def g2_scipy(contagens):
    """Segunda implementação: estatística G de independência (linha de origem a linha de origem)
    numa tabela de contingência grupo × destino, por scipy.stats.chi2_contingency."""
    contagens = [np.asarray(C) for C in contagens]
    agregada = sum(contagens)
    g2, gl = 0.0, 0
    for i in range(agregada.shape[0]):
        colunas = agregada[i] > 0
        tabela = np.array([C[i, colunas] for C in contagens])
        if colunas.sum() < 2:
            continue  # linha com um único destino: não há o que testar (contribui 0 a G² e a gl)
        estatistica, _, graus, _ = stats.chi2_contingency(tabela, correction=False, lambda_="log-likelihood")
        g2 += float(estatistica)
        gl += int(graus)
    return g2, gl


def analisar_sazonalidade(C_A, C_B, C_total):
    P_A, P_B, P = mk.estimar_P(C_A), mk.estimar_P(C_B), mk.estimar_P(C_total)
    g2, gl = g2_homogeneidade([C_A, C_B])
    g2_sp, gl_sp = g2_scipy([C_A, C_B])
    A = mk.potencia_quadrados(P_A, PASSOS_SEMESTRE) @ mk.potencia_quadrados(P_B, PASSOS_SEMESTRE)
    pi, pi_A_anual = mk.pi_sistema(P), mk.pi_sistema(A)
    return {
        "P_A": P_A, "P_B": P_B, "P": P, "A": A,
        "C_A": C_A, "C_B": C_B, "C_total": C_total,
        "g2": g2, "gl": gl, "g2_scipy": g2_sp, "gl_scipy": gl_sp,
        "quantil_95": float(stats.chi2.ppf(1 - ALFA, gl)),
        "p_valor": float(stats.chi2.sf(g2, gl)),
        "pi": pi, "pi_anual": pi_A_anual,
        "pi_A": mk.pi_sistema(P_A), "pi_B": mk.pi_sistema(P_B),
        "dif_pi_anual": float(np.abs(pi_A_anual - pi).sum()),
    }


# ---------------------------------------------------------------------------
# (b) Cadeia de 2ª ordem
# ---------------------------------------------------------------------------

def estado(i, j):
    """Índice do estado ampliado (X_t-1, X_t) = (i, j), com i, j em 0..3."""
    return N * i + j


def rotulos_16():
    return [f"({i},{j})" for i in e1.NIVEIS for j in e1.NIVEIS]


def matriz_16(T, P1):
    """Matriz 16 × 16 da cadeia de 2ª ordem: p((i,j) -> (j,k)) = n_ijk / n_ij.

    Pares (i, j) sem nenhuma trinca observada recebem a linha de 1ª ordem
    p((i,j) -> (j,k)) = P1[j, k], para que a matriz fique estocástica. Esses pares
    estão listados em ``linhas_sem_dados``.
    """
    P16 = np.zeros((N * N, N * N))
    sem_dados = []
    for i in range(N):
        for j in range(N):
            total = T[i, j].sum()
            linha = T[i, j] / total if total > 0 else P1[j]
            if total == 0:
                sem_dados.append(f"({i + 1},{j + 1})")
            for k in range(N):
                P16[estado(i, j), estado(j, k)] = linha[k]
    return P16, sem_dados


def estrutura_ok(P16):
    """Só (i, j) -> (j, k) pode ter probabilidade positiva."""
    for origem in range(N * N):
        j = origem % N
        for destino in range(N * N):
            if P16[origem, destino] > 0 and destino // N != j:
                return False
    return True


def pi_16(P16, P1):
    """Distribuição estacionária de 16 estados.

    Pares (i, j) com P1[i, j] = 0 não podem ocorrer (não há transição i -> j) e
    ficam com probabilidade zero; o sistema é resolvido nos pares possíveis, que
    formam um conjunto fechado. Retorna pi por sistema linear e pelo método das
    potências (dois caminhos).
    """
    possiveis = [estado(i, j) for i in range(N) for j in range(N) if P1[i, j] > 0]
    sub = P16[np.ix_(possiveis, possiveis)]
    pi_sis, pi_pot = np.zeros(N * N), np.zeros(N * N)
    pi_sis[possiveis] = mk.pi_sistema(sub)
    pi_pot[possiveis] = mk.pi_potencias(sub)[0]
    return pi_sis, pi_pot


def log_verossimilhancas(T):
    """Log-verossimilhanças das ordens 1 e 2 nas mesmas trincas, parâmetros livres e n.

    Ordem 2: p_ijk = n_ijk / n_ij· ; ordem 1: p_jk = m_jk / m_j·, com m_jk = sum_i n_ijk.
    Parâmetros livres: em cada linha com dados, (entradas positivas - 1), como no G².
    """
    T = np.asarray(T, dtype=float)
    n = int(T.sum())
    linhas2 = T.sum(axis=2, keepdims=True)
    pos = T > 0
    l2 = float((T[pos] * np.log((T / np.where(linhas2 > 0, linhas2, 1))[pos])).sum())
    m = T.sum(axis=0)
    P1 = m / m.sum(axis=1, keepdims=True)
    l1 = float((T * np.log(np.where(T > 0, P1[None, :, :], 1))).sum())
    k1 = int(((m > 0).sum(axis=1) - 1).clip(min=0).sum())
    k2 = int(((T > 0).sum(axis=2) - 1).clip(min=0)[linhas2[..., 0] > 0].sum())
    # sensibilidade: parametrização completa, sem descontar zeros (N(N-1) e N^2(N-1) parâmetros)
    k1_cheio, k2_cheio = N * (N - 1), N * N * (N - 1)
    return {"n": n, "l1": l1, "l2": l2, "k1": k1, "k2": k2,
            "bic1": -2 * l1 + k1 * np.log(n), "bic2": -2 * l2 + k2 * np.log(n),
            "k1_cheio": k1_cheio, "k2_cheio": k2_cheio,
            "bic1_cheio": -2 * l1 + k1_cheio * np.log(n), "bic2_cheio": -2 * l2 + k2_cheio * np.log(n)}


def analisar_ordem(serie, P1):
    T = mk.contar_trincas(serie["SE"].to_numpy(), serie["nivel"].to_numpy())
    P16, sem_dados = matriz_16(T, P1)
    pi_sis, pi_pot = pi_16(P16, P1)
    marginal = pi_sis.reshape(N, N).sum(axis=0)  # soma em X_t-1: marginal em X_t
    lv = log_verossimilhancas(T)
    lr = 2 * (lv["l2"] - lv["l1"])
    gl_lr = lv["k2"] - lv["k1"]
    return {
        "T": T, "P16": P16, "linhas_sem_dados": sem_dados,
        "pi16": pi_sis, "pi16_potencias": pi_pot, "marginal": marginal,
        "pi1": mk.pi_sistema(P1), **lv,
        "lr": lr, "gl_lr": gl_lr, "p_valor_lr": float(stats.chi2.sf(lr, gl_lr)),
    }


# ---------------------------------------------------------------------------
# (c) Municípios
# ---------------------------------------------------------------------------

def populacoes(auditoria, arquivo_censo=ARQ_CENSO):
    """População do Censo 2022 (IBGE) se o arquivo congelado existir; senão, o campo pop do InfoDengue."""
    if Path(arquivo_censo).exists():
        censo = carregar_populacao(arquivo_censo)
        return auditoria["geocode"].map(censo), "Censo 2022 (IBGE, tabela 4709)"
    return auditoria["populacao"], "InfoDengue (campo pop) — Censo 2022 ainda não baixado"


def analisar_municipios(auditoria, dir_raw=e1.DIR_RAW, arquivo_censo=ARQ_CENSO):
    populacao, fonte = populacoes(auditoria, arquivo_censo)
    auditoria = auditoria.assign(populacao_analise=populacao)
    linhas = []
    for linha in auditoria[auditoria["elegivel"]].itertuples():
        C = e2.contagens_municipio(linha.geocode, dir_raw)
        P = mk.estimar_P(C)
        primitiva = mk.menor_k_positiva(P) is not None
        pi = mk.pi_sistema(P)
        linhas.append({
            "geocode": linha.geocode, "municipio": linha.municipio,
            "populacao": linha.populacao_analise, "fonte_populacao": fonte,
            "transicoes_validas": int(C.sum()), "semanas_nivel_4": int(linha.semanas_nivel_4),
            "pi_4": pi[NIVEL_ALTO - 1], "modulo_lambda2": mk.modulo_lambda2(P),
            "m_14": mk.primeira_passagem(P)[0, NIVEL_ALTO - 1], "primitiva": primitiva,
        })
    return pd.DataFrame(linhas).sort_values("pi_4", ascending=False).reset_index(drop=True), fonte


def figura_municipios(municipios, fonte, arquivo=FIG_MUNICIPIOS):
    nome_escolhido = municipios.loc[municipios["geocode"] == e1.GEOCODE_ESCOLHIDO, "municipio"].item()
    outros = municipios[~municipios["geocode"].isin([GEOCODE_SERRA, e1.GEOCODE_ESCOLHIDO])]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.scatter(outros["populacao"], outros["pi_4"], s=22, facecolors="white", edgecolors="0.35",
               linewidths=0.8, label="demais municípios elegíveis")
    for geocode, marcador, nome in [(GEOCODE_SERRA, "s", "Serra"), (e1.GEOCODE_ESCOLHIDO, "^", nome_escolhido)]:
        d = municipios[municipios["geocode"] == geocode]
        ax.scatter(d["populacao"], d["pi_4"], s=70, marker=marcador, color="black", label=nome, zorder=3)
        ax.annotate(nome, (d["populacao"].item(), d["pi_4"].item()), xytext=(6, 4),
                    textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel(f"População — {fonte.split(' —')[0]} (escala log)")
    ax.set_ylabel("π₄ (fração de longo prazo em nível 4)")
    ax.set_title(f"π₄ × população nos {len(municipios)} municípios elegíveis do ES")
    ax.grid(color="0.88", linewidth=0.5)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(arquivo, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Verificação e saída
# ---------------------------------------------------------------------------

def verificar(saz, ordem, municipios, tol_g2=TOL_G2):
    falhas = []
    if not np.array_equal(saz["C_A"] + saz["C_B"], saz["C_total"]):
        falhas.append("C_A + C_B difere da matriz de contagens do ES")
    if abs(saz["g2"] - saz["g2_scipy"]) >= tol_g2 or saz["gl"] != saz["gl_scipy"]:
        falhas.append(f"G² discorda entre as implementações: {saz['g2']:.6f} × {saz['g2_scipy']:.6f}, "
                      f"gl {saz['gl']} × {saz['gl_scipy']}")
    if not mk.eh_estocastica(saz["A"], 1e-10):
        falhas.append("matriz anual A não é estocástica")
    if not mk.eh_estocastica(ordem["P16"], TOL_ESTOCASTICA):
        falhas.append("alguma linha da matriz de 16 estados não é estocástica")
    if not estrutura_ok(ordem["P16"]):
        falhas.append("matriz de 16 estados tem transição fora da estrutura (i,j) -> (j,k)")
    if np.abs(ordem["pi16"] - ordem["pi16_potencias"]).sum() >= 1e-10:
        falhas.append("pi de 16 estados discorda entre sistema linear e potências")
    if not municipios["primitiva"].all():
        falhas.append(f"matriz não primitiva: {municipios.loc[~municipios['primitiva'], 'municipio'].tolist()}")
    if falhas:
        raise AssertionError("; ".join(falhas))


def tabelas(saz, ordem):
    sazonal = pd.DataFrame([{
        "G2": round(saz["g2"], CASAS), "G2_scipy": round(saz["g2_scipy"], CASAS),
        "gl": saz["gl"], "gl_scipy": saz["gl_scipy"],
        "quantil_chi2_0.95": round(saz["quantil_95"], CASAS), "p_valor": saz["p_valor"],
        "rejeita_homogeneidade_5pct": saz["g2"] > saz["quantil_95"],
        "transicoes_A": int(saz["C_A"].sum()), "transicoes_B": int(saz["C_B"].sum()),
        "dif_l1_pi_anual_pi": round(saz["dif_pi_anual"], CASAS),
    }])
    pi_sazonal = pd.DataFrame([
        {"distribuicao": nome, **{f"pi_{k}": round(v, CASAS) for k, v in zip(e1.NIVEIS, vetor)}}
        for nome, vetor in [("pi (P agregada)", saz["pi"]), ("pi de P_A (SE 1-26)", saz["pi_A"]),
                            ("pi de P_B (SE 27-53)", saz["pi_B"]),
                            ("pi da matriz anual A = P_A^26 P_B^26", saz["pi_anual"])]
    ])
    ordem_bic = pd.DataFrame([
        {"ordem": o, "log_verossimilhanca": round(ordem[f"l{o}"], CASAS), "n_trincas": ordem["n"],
         "parametros_livres": ordem[f"k{o}"], "BIC": round(ordem[f"bic{o}"], CASAS),
         "parametros_cheios": ordem[f"k{o}_cheio"], "BIC_cheio": round(ordem[f"bic{o}_cheio"], CASAS)}
        for o in (1, 2)
    ]).assign(
        razao_verossimilhanca=round(ordem["lr"], CASAS), gl_razao=ordem["gl_lr"],
        p_valor_razao=ordem["p_valor_lr"],
        ordem_preferida_bic=1 if ordem["bic1"] <= ordem["bic2"] else 2,
        ordem_preferida_bic_cheio=1 if ordem["bic1_cheio"] <= ordem["bic2_cheio"] else 2,
        pares_sem_trincas=";".join(ordem["linhas_sem_dados"]),
    )
    pi_ordem = pd.DataFrame([
        {"distribuicao": "marginal em X_t da pi de 16 estados",
         **{f"pi_{k}": round(v, CASAS) for k, v in zip(e1.NIVEIS, ordem["marginal"])}},
        {"distribuicao": "pi da cadeia de 1ª ordem",
         **{f"pi_{k}": round(v, CASAS) for k, v in zip(e1.NIVEIS, ordem["pi1"])}},
    ]).assign(dif_l1=round(float(np.abs(ordem["marginal"] - ordem["pi1"]).sum()), CASAS))
    return sazonal, pi_sazonal, ordem_bic, pi_ordem


def main():
    auditoria = pd.read_csv(e1.ARQ_AUDITORIA)
    geocodes = auditoria["geocode"].tolist()

    C_A, C_B = contagens_semestrais(geocodes)
    saz = analisar_sazonalidade(C_A, C_B, e2.contagens_es(geocodes))

    serie_serra = e1.carregar_serie(GEOCODE_SERRA)
    ordem = analisar_ordem(serie_serra, mk.estimar_P(e2.contagens_municipio(GEOCODE_SERRA)))

    municipios, fonte = analisar_municipios(auditoria)
    verificar(saz, ordem, municipios)

    sazonal, pi_sazonal, ordem_bic, pi_ordem = tabelas(saz, ordem)
    DIR_TABELAS.mkdir(parents=True, exist_ok=True)
    sazonal.to_csv(ARQ_SAZONAL, index=False)
    pi_sazonal.to_csv(ARQ_PI_SAZONAL, index=False)
    for nome, M in [("A", saz["P_A"]), ("B", saz["P_B"]), ("anual", saz["A"])]:
        e2.matriz_df(M, CASAS).to_csv(DIR_TABELAS / f"e8_P_{nome}_es.csv")
    ordem_bic.to_csv(ARQ_ORDEM, index=False)
    pi_ordem.to_csv(ARQ_PI_ORDEM, index=False)
    pd.DataFrame(ordem["P16"], index=rotulos_16(), columns=rotulos_16()).round(CASAS).to_csv(ARQ_P16)
    municipios.round(CASAS).to_csv(ARQ_MUNICIPIOS, index=False)
    municipios.head(10)[["municipio", "populacao", "transicoes_validas", "semanas_nivel_4", "pi_4",
                         "modulo_lambda2", "m_14"]].round(CASAS).to_csv(ARQ_TOP10, index=False)
    pd.DataFrame([{
        "soma_C_A_C_B_igual_C_ES": True,
        "dif_G2_implementacoes": abs(saz["g2"] - saz["g2_scipy"]), "gl_iguais": saz["gl"] == saz["gl_scipy"],
        "max_desvio_linhas_P16": float(np.abs(ordem["P16"].sum(axis=1) - 1).max()),
        "estrutura_16_estados_ok": estrutura_ok(ordem["P16"]),
        "dif_pi16_sistema_potencias": float(np.abs(ordem["pi16"] - ordem["pi16_potencias"]).sum()),
        "municipios_elegiveis": len(municipios), "todas_primitivas": bool(municipios["primitiva"].all()),
        "fonte_populacao": fonte,
    }]).to_csv(ARQ_VERIFICACAO, index=False)
    figura_municipios(municipios, fonte)

    print(f"(a) G² = {saz['g2']:.2f} (scipy: {saz['g2_scipy']:.2f}), gl = {saz['gl']}, "
          f"quantil 0,95 = {saz['quantil_95']:.2f}, p = {saz['p_valor']:.2e}; ‖π_anual − π‖₁ = {saz['dif_pi_anual']:.4f}")
    print(f"(b) Serra: BIC ordem 1 = {ordem['bic1']:.2f}, ordem 2 = {ordem['bic2']:.2f} "
          f"(k = {ordem['k1']} × {ordem['k2']}, n = {ordem['n']}); com parametrização cheia "
          f"(k = {ordem['k1_cheio']} × {ordem['k2_cheio']}): {ordem['bic1_cheio']:.2f} × {ordem['bic2_cheio']:.2f}; razão de verossimilhança = {ordem['lr']:.2f}, "
          f"gl = {ordem['gl_lr']}, p = {ordem['p_valor_lr']:.2e}")
    print(f"(c) {len(municipios)} municípios elegíveis; maior π4: {municipios.loc[0, 'municipio']} "
          f"({municipios.loc[0, 'pi_4']:.3f}); população: {fonte}")
    if "ainda não baixado" in fonte:
        print("AVISO: rode `python -m src.download_censo` uma vez para usar a população do Censo 2022")
    print(f"tabelas da Etapa 8 em {DIR_TABELAS.relative_to(RAIZ)}; figura em {FIG_MUNICIPIOS.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
# [/IA]
