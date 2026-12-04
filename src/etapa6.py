# [IA] Claude (Claude Opus 5.5) - 2026-12-03 - Etapa 6: nível 4 absorvente (N, t, desvio-padrão), B = N R com 1 e 4 absorventes, episódios nos dados com IC de Wilson de 95% e série de Neumann
"""Etapa 6. Quando o amarelo acende, o vermelho virá?

Para Serra, para o município escolhido e para o ES agregado (P sem suavização e
séries de etapa5.recortes; no ES, as 78 séries tratadas separadamente):
(a) nível 4 absorvente, transientes {1, 2, 3}: N = (I - Q)^-1, t = N 1 e o
desvio-padrão sqrt((2N - I) t - t∘t) do tempo até o primeiro vermelho
(markov.cadeia_absorvente); (b) transientes {2, 3} e absorventes {1, 4}: B = N R,
com verificação B 1 = 1 até 1e-12; (c) nos dados, os episódios que começam na
entrada em 2 vindo de 1 e terminam na primeira visita a 1 ou a 4, descartando os
censurados pelo fim da série e os que atravessam lacunas, com a proporção que
termina em 4 e o intervalo de confiança binomial de 95% de Wilson (escrito pela
fórmula), comparada com B(2 -> 4); (d) ||N - sum_{k=0}^{K} Q^k||_1 pela soma parcial
de Neumann (markov.neumann_parcial) para K = 1, 2, 5, 10, 20, 50, 100 e, como
rho(Q) fica perto de 1, também K = 200, 500, 1000.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import etapa1 as e1
from src import etapa5 as e5
from src import markov as mk

RAIZ = Path(__file__).resolve().parent.parent
DIR_TABELAS = RAIZ / "results" / "tabelas"
ARQ_TEMPO = DIR_TABELAS / "e6_tempo_ate_vermelho.csv"
ARQ_B = DIR_TABELAS / "e6_B.csv"
ARQ_EPISODIOS = DIR_TABELAS / "e6_episodios.csv"
ARQ_NEUMANN = DIR_TABELAS / "e6_neumann.csv"
ARQ_VERIFICACAO = DIR_TABELAS / "e6_verificacao.csv"
FIG_NEUMANN = RAIZ / "results" / "figuras" / "e6_neumann.png"

TRANSIENTES_A = [1, 2, 3]
ABSORVENTES_A = [4]
TRANSIENTES_B = [2, 3]
ABSORVENTES_B = [1, 4]
TOL_B = 1e-12
Z_95 = 1.959963984540054  # quantil 0,975 da normal padrão
POUCOS_EPISODIOS = 30
K_NEUMANN = (1, 2, 5, 10, 20, 50, 100)
K_EXTRA = (200, 500, 1000)  # rho(Q) ~ 0,96-0,99: com K = 100 a soma parcial ainda está longe de N
ESTILOS = [("-", "o"), ("--", "s"), ("-.", "^")]
CASAS = 6


def tempo_ate_vermelho(P, transientes=TRANSIENTES_A, absorventes=ABSORVENTES_A):
    """Nível 4 absorvente: N = (I - Q)^-1, t = N 1 e desvio-padrão sqrt(var), por mk.cadeia_absorvente."""
    r = mk.cadeia_absorvente(P, transientes, absorventes)
    rotulos = [f"nível {k}" for k in transientes]
    return {
        "N": pd.DataFrame(r["N"], index=rotulos, columns=rotulos),
        "tempos": pd.DataFrame({"t": r["t"], "desvio_padrao": np.sqrt(r["var"])},
                               index=pd.Index(transientes, name="partida")),
    }


def vermelho_antes_do_verde(P, transientes=TRANSIENTES_B, absorventes=ABSORVENTES_B):
    """Níveis 1 e 4 absorventes: B = N R, probabilidade de terminar em cada absorvente."""
    r = mk.cadeia_absorvente(P, transientes, absorventes)
    return pd.DataFrame(r["B"], index=[f"parte de {k}" for k in transientes],
                        columns=[f"termina em {k}" for k in absorventes])


def verificar(B, tol=TOL_B):
    falhas = []
    erro_soma = float(np.abs(B.to_numpy().sum(axis=1) - 1).max())
    if not erro_soma < tol:
        falhas.append(f"B 1 != 1: max |soma da linha - 1| = {erro_soma:.2e} >= {tol:.0e}")
    if np.any(B.to_numpy() < 0):
        falhas.append("B tem probabilidade negativa")
    if falhas:
        raise AssertionError("; ".join(falhas))
    return erro_soma


def episodios(serie):
    """Episódios que começam na entrada em 2 vindo diretamente de 1 e terminam na
    primeira visita seguinte a 1 ou a 4.

    Descarta os que chegam ao fim da série sem terminar e os que atravessam uma
    lacuna (semanas não consecutivas pelo calendário epidemiológico ou sem nível).
    """
    serie = serie[serie["nivel"].isin(e1.NIVEIS)].sort_values("SE")
    encontrados = []
    aberto = None
    indice_anterior = None
    nivel_anterior = None
    for se, nivel in zip(serie["SE"], serie["nivel"]):
        indice = mk.indice_semana(se)
        consecutiva = indice_anterior is not None and indice == indice_anterior + 1
        if not consecutiva:
            aberto = None
        if aberto is not None and nivel in (1, 4):
            encontrados.append((aberto, int(nivel)))
            aberto = None
        if aberto is None and consecutiva and nivel_anterior == 1 and nivel == 2:
            aberto = int(se)
        indice_anterior, nivel_anterior = indice, nivel
    return pd.DataFrame(encontrados, columns=["se_inicio", "desfecho"])


def episodios_recorte(series):
    return pd.concat([episodios(s) for s in series], ignore_index=True)


def intervalo_wilson(sucessos, n, z=Z_95):
    """IC de Wilson para uma proporção binomial:
    centro (p + z^2/2n) / (1 + z^2/n) e meia-largura z sqrt(p(1-p)/n + z^2/4n^2) / (1 + z^2/n)."""
    if n == 0:
        return float("nan"), float("nan")
    p = sucessos / n
    denominador = 1 + z ** 2 / n
    centro = (p + z ** 2 / (2 * n)) / denominador
    meia_largura = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denominador
    return centro - meia_largura, centro + meia_largura


def comparar_episodios(resultados, poucos=POUCOS_EPISODIOS):
    """Proporção de episódios 1 -> 2 que terminam em 4, IC de Wilson de 95% e B(2 -> 4) do modelo."""
    linhas = []
    for recorte, (P, series) in resultados.items():
        desfechos = episodios_recorte(series)["desfecho"]
        n, em_4 = len(desfechos), int((desfechos == 4).sum())
        inferior, superior = intervalo_wilson(em_4, n)
        b_24 = float(vermelho_antes_do_verde(P).loc["parte de 2", "termina em 4"])
        linhas.append({
            "recorte": recorte,
            "n_episodios": n,
            "terminam_em_4": em_4,
            "proporcao_observada": em_4 / n if n else float("nan"),
            "ic95_inferior": inferior,
            "ic95_superior": superior,
            "largura_ic": superior - inferior,
            "B_2_4_modelo": b_24,
            "B_dentro_do_ic": bool(inferior <= b_24 <= superior),
            "aviso": "sem episódios" if n == 0 else (f"poucos episódios (< {poucos}), IC largo" if n < poucos else ""),
        })
    return pd.DataFrame(linhas)


def diferencas_neumann(P, ks=K_NEUMANN + K_EXTRA, transientes=TRANSIENTES_A, absorventes=ABSORVENTES_A):
    """||N - sum_{k=0}^{K} Q^k||_1 (norma-1 matricial) para cada K, com a Q do item (a), e rho(Q)."""
    r = mk.cadeia_absorvente(P, transientes, absorventes)
    return {
        "diferencas": pd.Series([np.linalg.norm(r["N"] - mk.neumann_parcial(r["Q"], K), 1) for K in ks],
                                index=pd.Index(ks, name="K")),
        "raio_espectral": float(np.abs(np.linalg.eigvals(r["Q"])).max()),
    }


def figura_neumann(neumann, arquivo=FIG_NEUMANN):
    """||N - soma parcial||_1 em escala log; recortes distinguidos por tipo de linha e marcador."""
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for (recorte, d), (linha, marcador) in zip(neumann.items(), ESTILOS):
        ax.semilogy(d["diferencas"].index, d["diferencas"].to_numpy(), linestyle=linha, marker=marcador,
                    markersize=4, color="black", linewidth=0.9,
                    label=f"{recorte} (ρ(Q) = {d['raio_espectral']:.4f})")
    ax.axvline(max(K_NEUMANN), color="0.6", linewidth=0.8, linestyle=":", label=f"K = {max(K_NEUMANN)} (último K pedido)")
    ax.set_xlim(0, max(K_EXTRA) * 1.02)
    ax.set_xlabel("K (número de termos além de Q⁰)")
    ax.set_ylabel("‖N − Σₖ₌₀ᴷ Qᵏ‖₁")
    ax.set_title("Convergência da série de Neumann (nível 4 absorvente)")
    ax.grid(color="0.88", linewidth=0.5, which="major")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(arquivo, dpi=300)
    plt.close(fig)


def tabelas(resultados, neumann):
    tempos, matrizes_B, linhas_neumann, verificacao = [], [], [], []
    for recorte, (P, _) in resultados.items():
        a = tempo_ate_vermelho(P)
        tempos.append(a["tempos"].reset_index().assign(recorte=recorte))
        B = vermelho_antes_do_verde(P)
        erro_soma = verificar(B)
        matrizes_B.append(pd.DataFrame(B.to_numpy(), columns=[f"termina_em_{k}" for k in ABSORVENTES_B])
                          .assign(recorte=recorte, partida=TRANSIENTES_B))
        verificacao.append({"recorte": recorte, "max_desvio_soma_linhas_B": erro_soma, "tolerancia": TOL_B,
                            "B_nao_negativa": bool(np.all(B.to_numpy() >= 0)), "B1_igual_1": erro_soma < TOL_B})
        d = neumann[recorte]
        for K, dif in d["diferencas"].items():
            linhas_neumann.append({"recorte": recorte, "K": K, "norma1_N_menos_soma_parcial": dif,
                                   "K_pedido_no_enunciado": K in K_NEUMANN, "raio_espectral_Q": d["raio_espectral"]})
    ordem = lambda df, primeiras: df[primeiras + [c for c in df.columns if c not in primeiras]]
    return (ordem(pd.concat(tempos, ignore_index=True), ["recorte"]).round(CASAS),
            ordem(pd.concat(matrizes_B, ignore_index=True), ["recorte", "partida"]).round(CASAS),
            pd.DataFrame(linhas_neumann),
            pd.DataFrame(verificacao))


def main():
    auditoria = pd.read_csv(e1.ARQ_AUDITORIA)
    resultados = e5.recortes(auditoria)

    neumann = {recorte: diferencas_neumann(P) for recorte, (P, _) in resultados.items()}
    tempos, B, tabela_neumann, verificacao = tabelas(resultados, neumann)
    comparacao = comparar_episodios(resultados)

    DIR_TABELAS.mkdir(parents=True, exist_ok=True)
    tempos.to_csv(ARQ_TEMPO, index=False)
    B.to_csv(ARQ_B, index=False)
    comparacao.round(CASAS).to_csv(ARQ_EPISODIOS, index=False)
    tabela_neumann.to_csv(ARQ_NEUMANN, index=False)
    verificacao.to_csv(ARQ_VERIFICACAO, index=False)
    for recorte, (P, _) in resultados.items():
        tempo_ate_vermelho(P)["N"].round(CASAS).to_csv(DIR_TABELAS / f"e6_N_{e5.nome_arquivo(recorte)}.csv")
    figura_neumann(neumann)

    t_de_1 = tempos[tempos["partida"] == 1].set_index("recorte")
    por_recorte = comparacao.set_index("recorte")
    for recorte, d in neumann.items():
        c = por_recorte.loc[recorte]
        aviso = f" [{c['aviso']}]" if c["aviso"] else ""
        print(f"{recorte}: t(1 -> 4) = {t_de_1.loc[recorte, 't']:.2f} ± {t_de_1.loc[recorte, 'desvio_padrao']:.2f} semanas; "
              f"B(2 -> 4) = {c['B_2_4_modelo']:.3f} × observado {c['proporcao_observada']:.3f} "
              f"(n = {c['n_episodios']}, IC95% Wilson [{c['ic95_inferior']:.3f}; {c['ic95_superior']:.3f}]){aviso}; "
              f"Neumann K = 100: {d['diferencas'][100]:.1e}, K = 1000: {d['diferencas'][1000]:.1e}")
    print(f"tabelas da Etapa 6 em {DIR_TABELAS.relative_to(RAIZ)}; figura em {FIG_NEUMANN.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
# [/IA]
