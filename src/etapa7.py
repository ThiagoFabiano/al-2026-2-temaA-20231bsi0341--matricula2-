# [IA] Claude (Claude Opus 5.5) - 2026-12-04 - Etapa 7: validação fora da amostra (treino 2015-2022, teste 2023-2025), Brier e log-score × persistência e climatologia
"""Etapa 7. A matriz prevê bem o que não viu?

Para Serra e para o município escolhido: P_treino estimada só com transições
cujas duas semanas estão em 2015-2022; para cada semana t de 2023-2025 com nível
observado e cada horizonte h em {1, 4, 8}, a previsão p = e_{X_t} P_treino^h é
comparada com X_{t+h} (também em 2023-2025). Pontuações: Brier multicategoria
BS = (1/T) sum ||p_t - e_{X_t+h}||_2^2 e logarítmica -(1/T) sum ln p_t(X_t+h),
com piso de 1e-6. Referências: persistência (p = e_{X_t}) e climatologia
(p = pi_treino). Inclui o gráfico de 2024 com a probabilidade prevista do nível 4
em h = 4 e o nível observado.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import etapa1 as e1
from src import markov as mk
from src.download import GEOCODE_SERRA

RAIZ = Path(__file__).resolve().parent.parent
DIR_TABELAS = RAIZ / "results" / "tabelas"
ARQ_PONTUACOES = DIR_TABELAS / "e7_pontuacoes.csv"
ARQ_TREINO = DIR_TABELAS / "e7_treino.csv"
ARQ_PREVISOES_2024 = DIR_TABELAS / "e7_previsoes_2024_h4.csv"
ARQ_VERIFICACAO = DIR_TABELAS / "e7_verificacao.csv"
FIG_2024 = RAIZ / "results" / "figuras" / "e7_previsao_2024_h4.png"

ANO_FIM_TREINO = 2022
ANO_INICIO_TESTE = 2023
HORIZONTES = (1, 4, 8)
METODOS = ("cadeia de Markov", "persistência", "climatologia")
PISO_LOG = 1e-6
TOL_SOMA = 1e-12
NIVEL_ALTO = 4
H_FIGURA = 4
ANO_FIGURA = 2024
CASAS = 6


def recortes(auditoria, dir_raw=e1.DIR_RAW):
    por_geocode = auditoria.set_index("geocode")
    nome_escolhido = por_geocode.loc[e1.GEOCODE_ESCOLHIDO, "municipio"]
    return {
        "Serra": e1.carregar_serie(GEOCODE_SERRA, dir_raw)[["SE", "nivel"]],
        nome_escolhido: e1.carregar_serie(e1.GEOCODE_ESCOLHIDO, dir_raw)[["SE", "nivel"]],
    }


def separar(serie, ano_fim_treino=ANO_FIM_TREINO):
    """Divide a série em treino (SE até ano_fim_treino) e teste (depois disso)."""
    ano = serie["SE"] // 100
    return serie[ano <= ano_fim_treino].reset_index(drop=True), serie[ano > ano_fim_treino].reset_index(drop=True)


def estimar_treino(treino):
    """P_treino e pi_treino só com as transições dentro do período de treino."""
    C = mk.contar_transicoes(treino["SE"].to_numpy(), treino["nivel"].to_numpy())
    P = mk.estimar_P(C)
    return C, P, mk.pi_sistema(P)


def pares_teste(teste, h):
    """Pares (t, X_t, X_t+h) do período de teste, com as duas semanas observadas.

    t + h é contado pelo calendário epidemiológico; semanas intermediárias podem
    faltar, porque a previsão só usa X_t.
    """
    validas = teste[teste["nivel"].isin(e1.NIVEIS)]
    por_indice = {mk.indice_semana(se): (int(se), int(nv)) for se, nv in zip(validas["SE"], validas["nivel"])}
    pares = []
    for indice, (se, nivel) in sorted(por_indice.items()):
        alvo = por_indice.get(indice + h)
        if alvo is not None:
            pares.append((se, nivel, alvo[0], alvo[1]))
    return pd.DataFrame(pares, columns=["SE_origem", "nivel_origem", "SE_alvo", "nivel_alvo"])


def previsoes(P, pi, niveis_origem, h, metodo):
    """Matriz T x 4 com as distribuições previstas por um método."""
    n = P.shape[0]
    origem = np.asarray(niveis_origem, dtype=int) - 1
    if metodo == "cadeia de Markov":
        return mk.potencia_quadrados(P, h)[origem]
    if metodo == "persistência":
        return np.eye(n)[origem]
    if metodo == "climatologia":
        return np.tile(pi, (len(origem), 1))
    raise ValueError(f"método desconhecido: {metodo}")


def brier(prev, observados):
    """Brier multicategoria: média de ||p_t - e_{X_t+h}||_2^2."""
    alvo = np.eye(prev.shape[1])[np.asarray(observados, dtype=int) - 1]
    return float(((prev - alvo) ** 2).sum(axis=1).mean())


def log_score(prev, observados, piso=PISO_LOG):
    """Pontuação logarítmica -(1/T) sum ln max(p_t(X_t+h), piso)."""
    p_obs = prev[np.arange(len(prev)), np.asarray(observados, dtype=int) - 1]
    return float(-np.log(np.maximum(p_obs, piso)).mean())


def avaliar(serie):
    treino, teste = separar(serie)
    C, P, pi = estimar_treino(treino)
    linhas, somas = [], []
    for h in HORIZONTES:
        pares = pares_teste(teste, h)
        for metodo in METODOS:
            prev = previsoes(P, pi, pares["nivel_origem"], h, metodo)
            somas.append(float(np.abs(prev.sum(axis=1) - 1).max()))
            linhas.append({
                "h": h, "metodo": metodo, "n_previsoes": len(pares),
                "brier": brier(prev, pares["nivel_alvo"]),
                "log_score": log_score(prev, pares["nivel_alvo"]),
                "observacoes_com_prob_zero": int((prev[np.arange(len(prev)), pares["nivel_alvo"] - 1] == 0).sum()),
            })
    pontuacoes = pd.DataFrame(linhas)
    clim = pontuacoes[pontuacoes["metodo"] == "climatologia"].set_index("h")["brier"]
    pontuacoes["brier_skill_vs_climatologia"] = 1 - pontuacoes["brier"] / pontuacoes["h"].map(clim)
    return {
        "treino": treino, "teste": teste, "C": C, "P": P, "pi": pi,
        "pontuacoes": pontuacoes,
        "max_desvio_soma": max(somas),
        "max_se_treino": int(treino["SE"].max()),
        "min_se_teste": int(teste["SE"].min()),
    }


def verificar(r, tol=TOL_SOMA):
    falhas = []
    if r["max_desvio_soma"] >= tol:
        falhas.append(f"previsão que não soma 1: desvio {r['max_desvio_soma']:.2e}")
    if r["max_se_treino"] // 100 > ANO_FIM_TREINO:
        falhas.append(f"treino contém semana do período de teste: {r['max_se_treino']}")
    if r["min_se_teste"] // 100 < ANO_INICIO_TESTE:
        falhas.append(f"teste contém semana do período de treino: {r['min_se_teste']}")
    # nenhuma transição de treino pode chegar a uma semana de teste
    C_conferencia = mk.contar_transicoes(r["treino"]["SE"].to_numpy(), r["treino"]["nivel"].to_numpy(),
                                         incluir_inicio=lambda se: se // 100 <= ANO_FIM_TREINO)
    if not np.array_equal(C_conferencia, r["C"]):
        falhas.append("contagens de treino dependem de semanas fora do treino")
    if not mk.eh_estocastica(r["P"]):
        falhas.append("P_treino não é estocástica")
    if falhas:
        raise AssertionError("; ".join(falhas))


def previsoes_ano(r, h=H_FIGURA, ano=ANO_FIGURA, nivel=NIVEL_ALTO):
    """Probabilidade prevista do nível 4 para cada semana-alvo do ano, com o nível observado."""
    pares = pares_teste(r["teste"], h)
    pares = pares[pares["SE_alvo"] // 100 == ano].reset_index(drop=True)
    prev = previsoes(r["P"], r["pi"], pares["nivel_origem"], h, "cadeia de Markov")
    return pares.assign(
        prob_nivel4=prev[:, nivel - 1],
        prob_nivel4_climatologia=r["pi"][nivel - 1],
        data_alvo=[e1.data_da_semana(se) for se in pares["SE_alvo"]],
    )


def figura_2024(series_ano, arquivo=FIG_2024):
    fig, eixos = plt.subplots(len(series_ano), 1, figsize=(10, 3.2 * len(series_ano)), sharex=True)
    eixos = np.atleast_1d(eixos)
    for ax, (recorte, d) in zip(eixos, series_ano.items()):
        ax.plot(d["data_alvo"], d["prob_nivel4"], color="black", marker="o", markersize=3, linewidth=1.1,
                label=f"P(nível 4) prevista, h = {H_FIGURA}")
        ax.axhline(d["prob_nivel4_climatologia"].iloc[0], color="black", linestyle=":", linewidth=1,
                   label="climatologia (π₄ de treino)")
        ax.set_ylim(-0.02, 1.02)
        ax.set_ylabel("Probabilidade")
        ax2 = ax.twinx()
        ax2.step(d["data_alvo"], d["nivel_alvo"], where="mid", color="0.55", linewidth=2.2, alpha=0.8,
                 label="nível observado")
        ax2.set_ylim(0.5, 4.5)
        ax2.set_yticks(e1.NIVEIS)
        ax2.set_ylabel("Nível observado")
        linhas = ax.get_legend_handles_labels()
        linhas2 = ax2.get_legend_handles_labels()
        ax.legend(linhas[0] + linhas2[0], linhas[1] + linhas2[1], frameon=False, fontsize=8, loc="upper right")
        ax.set_title(f"{recorte}: previsão do nível 4 com 4 semanas de antecedência, {ANO_FIGURA}")
        ax.grid(axis="y", color="0.88", linewidth=0.5)
    eixos[-1].set_xlabel("Semana-alvo (início)")
    fig.tight_layout()
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(arquivo, dpi=300)
    plt.close(fig)


def main():
    auditoria = pd.read_csv(e1.ARQ_AUDITORIA)
    resultados = {}
    for recorte, serie in recortes(auditoria).items():
        r = avaliar(serie)
        verificar(r)
        resultados[recorte] = r

    pontuacoes = pd.concat([r["pontuacoes"].assign(recorte=recorte) for recorte, r in resultados.items()],
                           ignore_index=True)
    pontuacoes = pontuacoes[["recorte", "h", "metodo", "n_previsoes", "brier", "log_score",
                             "brier_skill_vs_climatologia", "observacoes_com_prob_zero"]]
    treino = pd.DataFrame([{
        "recorte": recorte, "transicoes_treino": int(r["C"].sum()),
        "max_SE_treino": r["max_se_treino"], "min_SE_teste": r["min_se_teste"],
        **{f"pi_treino_{k}": round(p, CASAS) for k, p in zip(e1.NIVEIS, r["pi"])},
        "modulo_lambda2_treino": round(mk.modulo_lambda2(r["P"]), CASAS),
        "meia_vida_treino": round(mk.meia_vida(r["P"]), CASAS),
    } for recorte, r in resultados.items()])
    verificacao = pd.DataFrame([{
        "recorte": recorte, "max_desvio_soma_previsoes": r["max_desvio_soma"], "tolerancia": TOL_SOMA,
        "max_SE_treino": r["max_se_treino"], "min_SE_teste": r["min_se_teste"], "sem_vazamento": True,
    } for recorte, r in resultados.items()])
    series_ano = {recorte: previsoes_ano(r) for recorte, r in resultados.items()}

    DIR_TABELAS.mkdir(parents=True, exist_ok=True)
    pontuacoes.round(CASAS).to_csv(ARQ_PONTUACOES, index=False)
    treino.to_csv(ARQ_TREINO, index=False)
    verificacao.to_csv(ARQ_VERIFICACAO, index=False)
    pd.concat([d.assign(recorte=recorte) for recorte, d in series_ano.items()], ignore_index=True)[
        ["recorte", "SE_origem", "nivel_origem", "SE_alvo", "nivel_alvo", "prob_nivel4", "prob_nivel4_climatologia"]
    ].round(CASAS).to_csv(ARQ_PREVISOES_2024, index=False)
    figura_2024(series_ano)

    for recorte in resultados:
        tabela = pontuacoes[pontuacoes["recorte"] == recorte].pivot(index="h", columns="metodo", values="brier")
        melhores = ", ".join(f"h={h}: {tabela.loc[h].idxmin()}" for h in HORIZONTES)
        print(f"{recorte}: melhor Brier por horizonte -> {melhores}")
    print(f"tabelas da Etapa 7 em {DIR_TABELAS.relative_to(RAIZ)}; figura em {FIG_2024.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
# [/IA]
