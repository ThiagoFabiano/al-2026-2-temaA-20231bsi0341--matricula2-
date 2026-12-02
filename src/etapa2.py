# [IA] Claude Code - 2026-11-28 - Etapa 2: matriz de contagens, estimação de P por máxima verossimilhança, erros-padrão e suavização de Laplace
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
FIG_MAPAS = RAIZ / "results" / "figuras" / "e2_mapas_P.png"
ARQ_PI_LAPLACE = DIR_TABELAS / "e2_pi_laplace.csv"
ARQ_VERIFICACAO = DIR_TABELAS / "e2_verificacao.csv"

ALPHA = 0.5
CASAS = 6
ROTULOS = [f"nível {k}" for k in e1.NIVEIS]


def contagens_municipio(geocode, dir_raw=e1.DIR_RAW):
    serie = e1.carregar_serie(geocode, dir_raw)
    return mk.contar_transicoes(serie["SE"].to_numpy(), serie["nivel"].to_numpy())


def contagens_es(geocodes, dir_raw=e1.DIR_RAW):
    return sum(contagens_municipio(g, dir_raw) for g in geocodes)


def estimar(C, alpha=ALPHA):
    P = mk.estimar_P(C)
    P_alpha = mk.estimar_P(C, alpha=alpha)
    pi = mk.pi_sistema(P)
    pi_alpha = mk.pi_sistema(P_alpha)
    return {
        "C": C,
        "P": P,
        "erro_padrao": mk.erros_padrao(C),
        "P_alpha": P_alpha,
        "pi": pi,
        "pi_alpha": pi_alpha,
        "dif_pi_l1": float(np.abs(pi - pi_alpha).sum()),
    }


def verificar(resultado, transicoes_e1, tol=mk.TOL_ESTOCASTICA):
    verificacoes = {
        "P_nao_negativa": bool(np.all(resultado["P"] >= 0)),
        "max_desvio_soma_linhas_P": float(np.abs(resultado["P"].sum(axis=1) - 1).max()),
        "P_alpha_nao_negativa": bool(np.all(resultado["P_alpha"] >= 0)),
        "max_desvio_soma_linhas_P_alpha": float(np.abs(resultado["P_alpha"].sum(axis=1) - 1).max()),
        "soma_C": int(resultado["C"].sum()),
        "transicoes_validas_e1": int(transicoes_e1),
    }
    falhas = []
    if not (mk.eh_estocastica(resultado["P"], tol) and verificacoes["P_nao_negativa"]):
        falhas.append("P estimada não é estocástica")
    if not (mk.eh_estocastica(resultado["P_alpha"], tol) and verificacoes["P_alpha_nao_negativa"]):
        falhas.append("P com Laplace não é estocástica")
    if verificacoes["soma_C"] != verificacoes["transicoes_validas_e1"]:
        falhas.append("soma de C difere das transições válidas da Etapa 1")
    if falhas:
        raise AssertionError("; ".join(falhas))
    return verificacoes


def matriz_df(M, decimais=None):
    df = pd.DataFrame(M, index=ROTULOS, columns=ROTULOS)
    return df.round(decimais) if decimais is not None else df


def salvar_tabelas(nome, resultado, dir_tabelas=DIR_TABELAS):
    dir_tabelas.mkdir(parents=True, exist_ok=True)
    matriz_df(resultado["C"]).to_csv(dir_tabelas / f"e2_C_{nome}.csv")
    matriz_df(resultado["P"], CASAS).to_csv(dir_tabelas / f"e2_P_{nome}.csv")
    matriz_df(resultado["erro_padrao"], CASAS).to_csv(dir_tabelas / f"e2_erro_padrao_{nome}.csv")
    matriz_df(resultado["P_alpha"], CASAS).to_csv(dir_tabelas / f"e2_P_laplace_{nome}.csv")


def figura_mapas(resultados, arquivo=FIG_MAPAS):
    fig, eixos = plt.subplots(1, len(resultados), figsize=(5 * len(resultados), 4.6))
    for ax, (titulo, resultado) in zip(eixos, resultados.items()):
        P, ep = resultado["P"], resultado["erro_padrao"]
        imagem = ax.imshow(P, cmap="Greys", vmin=0, vmax=1)
        for i in range(P.shape[0]):
            for j in range(P.shape[1]):
                cor = "white" if P[i, j] > 0.5 else "black"
                ax.text(j, i, f"{P[i, j]:.3f}\n±{ep[i, j]:.3f}", ha="center", va="center", fontsize=8, color=cor)
        ax.set_xticks(range(len(e1.NIVEIS)), e1.NIVEIS)
        ax.set_yticks(range(len(e1.NIVEIS)), e1.NIVEIS)
        ax.set_xlabel("Nível na semana t+1")
        ax.set_ylabel("Nível na semana t")
        ax.set_title(f"{titulo} (n = {int(resultado['C'].sum())})")
    fig.colorbar(imagem, ax=eixos, fraction=0.02, label="Probabilidade estimada")
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(arquivo, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    auditoria = pd.read_csv(e1.ARQ_AUDITORIA)
    transicoes = auditoria.set_index("geocode")["transicoes_validas"]
    nome_escolhido = auditoria.set_index("geocode").loc[e1.GEOCODE_ESCOLHIDO, "municipio"]

    recortes = {
        "serra": ("Serra", contagens_municipio(GEOCODE_SERRA), transicoes[GEOCODE_SERRA]),
        "escolhido": (nome_escolhido, contagens_municipio(e1.GEOCODE_ESCOLHIDO), transicoes[e1.GEOCODE_ESCOLHIDO]),
        "es": ("ES agregado", contagens_es(auditoria["geocode"]), transicoes.sum()),
    }

    resultados, linhas_pi, linhas_verificacao = {}, [], []
    for chave, (titulo, C, transicoes_e1) in recortes.items():
        resultado = estimar(C)
        verificacoes = verificar(resultado, transicoes_e1)
        salvar_tabelas(chave, resultado)
        resultados[titulo] = resultado
        linhas_verificacao.append({"recorte": titulo, **verificacoes})
        for k, (p, p_alpha) in enumerate(zip(resultado["pi"], resultado["pi_alpha"]), start=1):
            linhas_pi.append({"recorte": titulo, "nivel": k, "pi": round(p, CASAS), "pi_laplace": round(p_alpha, CASAS)})
        linhas_pi.append({"recorte": titulo, "nivel": "||pi - pi_alpha||_1", "pi": round(resultado["dif_pi_l1"], CASAS + 3), "pi_laplace": ""})
        print(f"{titulo}: soma de C = {int(C.sum())}, ||pi - pi_alpha||_1 = {resultado['dif_pi_l1']:.2e}")

    pd.DataFrame(linhas_pi).to_csv(ARQ_PI_LAPLACE, index=False)
    pd.DataFrame(linhas_verificacao).to_csv(ARQ_VERIFICACAO, index=False)
    figura_mapas(resultados)
    print(f"tabelas da Etapa 2 em {DIR_TABELAS.relative_to(RAIZ)}; mapas de calor em {FIG_MAPAS.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
# [/IA]
