# [IA] Claude (Claude Opus 5.5) - 2026-12-02 - Etapa 3: distribuição estacionária por três métodos, primitividade e comparação com a ocupação empírica
"""Etapa 3. Para onde a cadeia vai no longo prazo?

Para Serra, para o município escolhido e para o ES agregado:
(i) pi pelo sistema linear (P^T - I) pi^T = 0 com normalização;
(ii) pi pelo método das potências, escrito explicitamente em markov.pi_potencias,
     a partir de e1, e4 e da distribuição uniforme, até ||pi_(k+1) - pi_(k)||_1 < 1e-12;
(iii) pi como autovetor à esquerda de lambda = 1 (autovetor de P^T).
Também calcula o menor k com P^k > 0, compara com o limite de Wielandt
(n-1)^2 + 1 e compara pi com a frequência empírica de ocupação de cada nível.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import etapa1 as e1
from src import etapa2 as e2
from src import markov as mk
from src.download import GEOCODE_SERRA

RAIZ = Path(__file__).resolve().parent.parent
DIR_TABELAS = RAIZ / "results" / "tabelas"
ARQ_METODOS = DIR_TABELAS / "e3_pi_metodos.csv"
ARQ_CONCORDANCIA = DIR_TABELAS / "e3_concordancia.csv"
ARQ_PRIMITIVIDADE = DIR_TABELAS / "e3_primitividade.csv"
ARQ_EMPIRICA = DIR_TABELAS / "e3_pi_vs_empirica.csv"
FIG_EMPIRICA = RAIZ / "results" / "figuras" / "e3_pi_vs_empirica.png"

TOL_POTENCIAS = 1e-12
TOL_CONCORDANCIA = 1e-10
CASAS = 6
COLUNAS_PI = [f"pi_{k}" for k in e1.NIVEIS]


def recortes(auditoria, dir_raw=e1.DIR_RAW):
    """Matrizes de contagens e semanas por nível dos três recortes analisados.

    Recalcula C a partir dos dados congelados (não lê os CSV arredondados da Etapa 2).
    """
    por_geocode = auditoria.set_index("geocode")
    colunas_nivel = [f"semanas_nivel_{k}" for k in e1.NIVEIS]
    nome_escolhido = por_geocode.loc[e1.GEOCODE_ESCOLHIDO, "municipio"]
    return {
        "Serra": (e2.contagens_municipio(GEOCODE_SERRA, dir_raw), por_geocode.loc[GEOCODE_SERRA, colunas_nivel]),
        nome_escolhido: (e2.contagens_municipio(e1.GEOCODE_ESCOLHIDO, dir_raw),
                         por_geocode.loc[e1.GEOCODE_ESCOLHIDO, colunas_nivel]),
        "ES agregado": (e2.contagens_es(auditoria["geocode"], dir_raw), por_geocode[colunas_nivel].sum()),
    }


def iteracoes_previstas(P, tol=TOL_POTENCIAS):
    """Estimativa ln(tol) / ln|lambda_2| do número de iterações do método das potências."""
    return float(np.log(tol) / np.log(mk.modulo_lambda2(P)))


def analisar(P, semanas_por_nivel):
    """Calcula pi pelos três métodos e as grandezas de verificação de uma matriz."""
    n = P.shape[0]
    pi_sis = mk.pi_sistema(P)
    partidas = {"e1": mk.vetor_base(1, n), "e4": mk.vetor_base(4, n), "uniforme": np.full(n, 1 / n)}
    potencias = {nome: mk.pi_potencias(P, pi0, tol=TOL_POTENCIAS) for nome, pi0 in partidas.items()}
    pi_aut = mk.pi_autovetor(P)

    metodos = {"sistema linear": (pi_sis, np.nan)}
    for nome, (pi, iteracoes) in potencias.items():
        metodos[f"potências a partir de {nome}"] = (pi, iteracoes)
    metodos["autovetor à esquerda"] = (pi_aut, np.nan)

    semanas = np.asarray(semanas_por_nivel, dtype=float)
    empirica = semanas / semanas.sum()
    return {
        "metodos": metodos,
        "max_discrepancia": max(np.abs(pi - pi_sis).sum() for pi, _ in metodos.values()),
        "residuos": {nome: float(np.abs(pi @ P - pi).sum()) for nome, (pi, _) in metodos.items()},
        "menor_k": mk.menor_k_positiva(P),
        "wielandt": (n - 1) ** 2 + 1,
        "lambda2": mk.modulo_lambda2(P),
        "iteracoes_previstas": iteracoes_previstas(P),
        "empirica": empirica,
        "semanas": semanas,
    }


def verificar(resultado, tol=TOL_CONCORDANCIA):
    falhas = []
    if resultado["max_discrepancia"] >= tol:
        falhas.append(f"métodos discordam: {resultado['max_discrepancia']:.2e} >= {tol:.0e}")
    if resultado["menor_k"] is None:
        falhas.append("matriz não é primitiva até o limite de Wielandt")
    for nome, (pi, _) in resultado["metodos"].items():
        if np.any(pi < -1e-15) or abs(pi.sum() - 1) > 1e-12:
            falhas.append(f"pi de '{nome}' não é uma distribuição")
    if falhas:
        raise AssertionError("; ".join(falhas))


def tabelas(resultados):
    metodos, concordancia, primitividade, empirica = [], [], [], []
    for recorte, r in resultados.items():
        pi_ref = r["metodos"]["sistema linear"][0]
        for metodo, (pi, iteracoes) in r["metodos"].items():
            metodos.append({
                "recorte": recorte, "metodo": metodo,
                **dict(zip(COLUNAS_PI, np.round(pi, CASAS))),
                "iteracoes": "" if np.isnan(iteracoes) else int(iteracoes),
                "dif_l1_sistema": float(np.abs(pi - pi_ref).sum()),
                "residuo_l1": r["residuos"][metodo],
            })
        concordancia.append({
            "recorte": recorte,
            "max_dif_l1_entre_metodos": r["max_discrepancia"],
            "tolerancia": TOL_CONCORDANCIA,
            "concorda": r["max_discrepancia"] < TOL_CONCORDANCIA,
            "max_residuo_l1": max(r["residuos"].values()),
            "modulo_lambda2": round(r["lambda2"], CASAS),
            "iteracoes_previstas_ln_tol_sobre_ln_lambda2": round(r["iteracoes_previstas"], 1),
            "iteracoes_observadas_min": min(int(i) for _, i in r["metodos"].values() if not np.isnan(i)),
            "iteracoes_observadas_max": max(int(i) for _, i in r["metodos"].values() if not np.isnan(i)),
        })
        primitividade.append({
            "recorte": recorte, "menor_k_Pk_positiva": r["menor_k"], "limite_wielandt": r["wielandt"],
            "primitiva": r["menor_k"] is not None,
        })
        for k, (p, f, s) in enumerate(zip(pi_ref, r["empirica"], r["semanas"]), start=1):
            empirica.append({
                "recorte": recorte, "nivel": k, "pi": round(p, CASAS), "frequencia_empirica": round(f, CASAS),
                "semanas_no_nivel": int(s), "diferenca": round(p - f, CASAS),
            })
        empirica.append({
            "recorte": recorte, "nivel": "||pi - freq||_1", "pi": "",
            "frequencia_empirica": "", "semanas_no_nivel": int(r["semanas"].sum()),
            "diferenca": round(float(np.abs(pi_ref - r["empirica"]).sum()), CASAS),
        })
    return (pd.DataFrame(metodos), pd.DataFrame(concordancia),
            pd.DataFrame(primitividade), pd.DataFrame(empirica))


def figura_empirica(resultados, arquivo=FIG_EMPIRICA):
    """Barras agrupadas pi x frequência empírica, legíveis em preto e branco."""
    fig, eixos = plt.subplots(1, len(resultados), figsize=(4.2 * len(resultados), 3.6), sharey=True)
    x = np.arange(len(e1.NIVEIS))
    largura = 0.38
    for ax, (recorte, r) in zip(eixos, resultados.items()):
        pi = r["metodos"]["sistema linear"][0]
        ax.bar(x - largura / 2, pi, largura, color="0.25", edgecolor="black", label="π (modelo)")
        ax.bar(x + largura / 2, r["empirica"], largura, color="white", edgecolor="black", hatch="///",
               label="Frequência empírica")
        ax.set_xticks(x, [str(k) for k in e1.NIVEIS])
        ax.set_xlabel("Nível de alerta")
        ax.set_title(recorte)
        ax.grid(axis="y", color="0.85", linewidth=0.5)
    eixos[0].set_ylabel("Proporção do tempo")
    eixos[0].legend(frameon=False)
    fig.tight_layout()
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(arquivo, dpi=300)
    plt.close(fig)


def main():
    auditoria = pd.read_csv(e1.ARQ_AUDITORIA)
    resultados = {}
    for recorte, (C, semanas) in recortes(auditoria).items():
        r = analisar(mk.estimar_P(C), semanas)
        verificar(r)
        resultados[recorte] = r

    metodos, concordancia, primitividade, empirica = tabelas(resultados)
    DIR_TABELAS.mkdir(parents=True, exist_ok=True)
    metodos.to_csv(ARQ_METODOS, index=False)
    concordancia.to_csv(ARQ_CONCORDANCIA, index=False)
    primitividade.to_csv(ARQ_PRIMITIVIDADE, index=False)
    empirica.to_csv(ARQ_EMPIRICA, index=False)
    figura_empirica(resultados)

    for linha in concordancia.itertuples():
        print(f"{linha.recorte}: métodos concordam até {linha.max_dif_l1_entre_metodos:.1e}; "
              f"|λ2| = {linha.modulo_lambda2:.4f}; iterações {linha.iteracoes_observadas_min}–"
              f"{linha.iteracoes_observadas_max} (previsto ≈ {linha.iteracoes_previstas_ln_tol_sobre_ln_lambda2:.0f})")
    for linha in primitividade.itertuples():
        print(f"{linha.recorte}: menor k com P^k > 0 = {linha.menor_k_Pk_positiva} (Wielandt: {linha.limite_wielandt})")
    print(f"tabelas da Etapa 3 em {DIR_TABELAS.relative_to(RAIZ)}; figura em {FIG_EMPIRICA.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
# [/IA]
