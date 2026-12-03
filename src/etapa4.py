# [IA] Claude (Claude Opus 5.5) - 2026-12-02 - Etapa 4: espectro, meia-vida, P^52 por três caminhos, condicionamento de V e convergência para pi
"""Etapa 4. Por quanto tempo o presente informa o futuro?

Para Serra, para o município escolhido e para o ES agregado: os quatro
autovalores, |lambda_2| e a meia-vida n_1/2 = ln(1/2)/ln|lambda_2|; P^52 por
quadrados sucessivos (laço explícito em markov.potencia_quadrados), por
V Lambda^52 V^-1 e por multiplicação repetida, com a norma-1 das diferenças e
kappa_1(V) = ||V||_1 ||V^-1||_1; e as curvas ||e_i P^n - pi||_1 em escala
logarítmica com a reta de referência C|lambda_2|^n.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import etapa1 as e1
from src import etapa3 as e3
from src import markov as mk

RAIZ = Path(__file__).resolve().parent.parent
DIR_TABELAS = RAIZ / "results" / "tabelas"
ARQ_ESPECTRO = DIR_TABELAS / "e4_espectro.csv"
ARQ_RESUMO = DIR_TABELAS / "e4_resumo.csv"
ARQ_DISTANCIAS = DIR_TABELAS / "e4_distancias.csv"
FIG_CONVERGENCIA = RAIZ / "results" / "figuras" / "e4_convergencia.png"

EXPOENTE = 52
N_MAX = 150
N_AJUSTE = 30  # n em que a reta C|lambda_2|^n encosta na curva mais lenta
TOL_TRACO_DET = 1e-10
CASAS = 6
ESTILOS = [("-", "o"), ("--", "s"), ("-.", "^"), (":", "D")]
PISO_LOG = 1e-16


def nome_arquivo(recorte):
    return {"Serra": "serra", "ES agregado": "es"}.get(recorte, "escolhido")


def analisar(P):
    lam = mk.espectro(P)
    por_quadrados = mk.potencia_quadrados(P, EXPOENTE)
    por_diagonalizacao, kappa = mk.potencia_diagonalizacao(P, EXPOENTE)
    por_repeticao = mk.potencia_repetida(P, EXPOENTE)
    pi = mk.pi_sistema(P)
    distancias = np.array([mk.distancia_estacionaria(P, mk.vetor_base(i), pi, N_MAX) for i in e1.NIVEIS])
    lambda2 = float(np.abs(lam[1]))
    n = np.arange(N_MAX + 1)
    constante = float(distancias[:, N_AJUSTE].max() / lambda2 ** N_AJUSTE)
    return {
        "espectro": lam,
        "lambda2": lambda2,
        "lambda2_complexo": bool(abs(lam[1].imag) > 1e-12),
        "meia_vida": mk.meia_vida(P),
        "traco": float(np.trace(P)),
        "soma_autovalores": complex(lam.sum()),
        "det": float(np.linalg.det(P)),
        "prod_autovalores": complex(np.prod(lam)),
        "kappa1_V": kappa,
        "P52_quadrados": por_quadrados,
        "P52_diagonalizacao": por_diagonalizacao,
        "dif_quadrados_diag": float(np.linalg.norm(por_quadrados - por_diagonalizacao, 1)),
        "dif_quadrados_repeticao": float(np.linalg.norm(por_quadrados - por_repeticao, 1)),
        "distancias": distancias,
        "constante": constante,
        "referencia": constante * lambda2 ** n,
        "pi": pi,
    }


def verificar(r, tol=TOL_TRACO_DET):
    falhas = []
    if abs(r["soma_autovalores"] - r["traco"]) >= tol:
        falhas.append(f"soma dos autovalores difere do traço: {abs(r['soma_autovalores'] - r['traco']):.2e}")
    if abs(r["prod_autovalores"] - r["det"]) >= tol:
        falhas.append(f"produto dos autovalores difere do determinante: {abs(r['prod_autovalores'] - r['det']):.2e}")
    if not mk.eh_estocastica(r["P52_quadrados"], 1e-10):
        falhas.append("P^52 não é estocástica")
    if falhas:
        raise AssertionError("; ".join(falhas))


def tabelas(resultados):
    espectro, resumo, distancias = [], [], []
    for recorte, r in resultados.items():
        for k, lam in enumerate(r["espectro"], start=1):
            espectro.append({"recorte": recorte, "k": k, "real": round(lam.real, CASAS),
                             "imag": round(lam.imag, CASAS), "modulo": round(abs(lam), CASAS)})
        resumo.append({
            "recorte": recorte,
            "modulo_lambda2": round(r["lambda2"], CASAS),
            "lambda2_complexo": r["lambda2_complexo"],
            "meia_vida_semanas": round(r["meia_vida"], CASAS),
            "traco": round(r["traco"], CASAS),
            "erro_soma_autovalores_traco": abs(r["soma_autovalores"] - r["traco"]),
            "determinante": round(r["det"], CASAS + 2),
            "erro_produto_autovalores_det": abs(r["prod_autovalores"] - r["det"]),
            "kappa1_V": round(r["kappa1_V"], CASAS),
            "norma1_P52_quadrados_menos_diag": r["dif_quadrados_diag"],
            "norma1_P52_quadrados_menos_repeticao": r["dif_quadrados_repeticao"],
            "constante_C_referencia": round(r["constante"], CASAS),
        })
        for n in range(N_MAX + 1):
            distancias.append({"recorte": recorte, "n": n,
                               **{f"dist_e{i}": r["distancias"][i - 1, n] for i in e1.NIVEIS},
                               "referencia_C_lambda2_n": r["referencia"][n]})
    return pd.DataFrame(espectro), pd.DataFrame(resumo), pd.DataFrame(distancias)


def salvar_P52(recorte, r, dir_tabelas=DIR_TABELAS):
    rotulos = [f"nível {k}" for k in e1.NIVEIS]
    pd.DataFrame(r["P52_quadrados"], index=rotulos, columns=rotulos).round(CASAS).to_csv(
        dir_tabelas / f"e4_P52_{nome_arquivo(recorte)}.csv")


def figura_convergencia(resultados, arquivo=FIG_CONVERGENCIA):
    """||e_i P^n - pi||_1 em escala log; curvas distinguidas por tipo de linha e marcador."""
    fig, eixos = plt.subplots(1, len(resultados), figsize=(4.6 * len(resultados), 4), sharey=True)
    n = np.arange(N_MAX + 1)
    for ax, (recorte, r) in zip(eixos, resultados.items()):
        for i, (linha, marcador) in zip(e1.NIVEIS, ESTILOS):
            ax.semilogy(n, np.maximum(r["distancias"][i - 1], PISO_LOG), linestyle=linha, marker=marcador,
                        markevery=15, markersize=4, color="black", linewidth=0.9, label=f"partida em e{i}")
        ax.semilogy(n, r["referencia"], color="0.55", linewidth=2.2, alpha=0.8,
                    label=f"C|λ2|ⁿ, |λ2| = {r['lambda2']:.4f}")
        ax.set_xlabel("n (semanas)")
        ax.set_title(f"{recorte} (n½ = {r['meia_vida']:.2f} sem.)")
        ax.set_ylim(1e-10, 3)
        ax.grid(color="0.88", linewidth=0.5, which="major")
        ax.legend(frameon=False, fontsize=7)
    eixos[0].set_ylabel("‖eᵢPⁿ − π‖₁")
    fig.tight_layout()
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(arquivo, dpi=300)
    plt.close(fig)


def main():
    auditoria = pd.read_csv(e1.ARQ_AUDITORIA)
    resultados = {}
    for recorte, (C, _) in e3.recortes(auditoria).items():
        r = analisar(mk.estimar_P(C))
        verificar(r)
        resultados[recorte] = r

    espectro, resumo, distancias = tabelas(resultados)
    DIR_TABELAS.mkdir(parents=True, exist_ok=True)
    espectro.to_csv(ARQ_ESPECTRO, index=False)
    resumo.to_csv(ARQ_RESUMO, index=False)
    distancias.to_csv(ARQ_DISTANCIAS, index=False)
    for recorte, r in resultados.items():
        salvar_P52(recorte, r)
    figura_convergencia(resultados)

    for linha in resumo.itertuples():
        complexo = " (λ2 complexo)" if linha.lambda2_complexo else ""
        print(f"{linha.recorte}: |λ2| = {linha.modulo_lambda2:.4f}{complexo}, meia-vida = "
              f"{linha.meia_vida_semanas:.2f} semanas, κ1(V) = {linha.kappa1_V:.2f}, "
              f"‖P52 quadrados − diag‖1 = {linha.norma1_P52_quadrados_menos_diag:.1e}")
    print(f"tabelas da Etapa 4 em {DIR_TABELAS.relative_to(RAIZ)}; figura em {FIG_CONVERGENCIA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
# [/IA]
