# [IA] Claude (Claude Opus 5.5) - 2026-12-03 - Etapa 5: permanência teórica × corridas observadas, durações do nível 4 × geométrica, M por sistemas e por Z com Kac, tempos empíricos de primeira passagem 1 -> 4 e 4 -> 1
"""Etapa 5. Quanto tempo se fica e quanto se demora a chegar?

Para Serra, para o município escolhido e para o ES agregado (P sem suavização;
no ES, as 78 séries tratadas separadamente): permanência média 1/(1 - p_ii) em
cada nível contra a média das corridas observadas, excluindo as censuradas pelo
início, pelo fim da série ou por lacunas; histograma das durações no nível 4
contra a geométrica p44^(k-1) (1 - p44); M = (m_ij) pelos quatro sistemas 3 x 3
(markov.primeira_passagem) e pela matriz Z = (I - P + 1 pi)^-1
(markov.primeira_passagem_Z), com Kac m_jj = 1/pi_j e concordância das duas M
até 1e-10; e tempos empíricos de primeira passagem de 1 para 4 e de 4 para 1,
contados a cada entrada na origem, contra m14 e m41.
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
ARQ_PERMANENCIA = DIR_TABELAS / "e5_permanencia.csv"
ARQ_VERIFICACAO = DIR_TABELAS / "e5_verificacao.csv"
ARQ_PRIMEIRA_PASSAGEM = DIR_TABELAS / "e5_primeira_passagem.csv"
FIG_DURACAO = RAIZ / "results" / "figuras" / "e5_duracao_nivel4.png"

NIVEL_ALTO = 4
COBERTURA_GEOMETRICA = 0.99
TOL_KAC = 1e-10
TOL_CONCORDANCIA_M = 1e-10
POUCOS_CASOS = 10
CASAS = 6


def series_nivel(geocodes, dir_raw=e1.DIR_RAW):
    return [e1.carregar_serie(g, dir_raw)[["SE", "nivel"]] for g in geocodes]


def recortes(auditoria, dir_raw=e1.DIR_RAW):
    """P sem suavização e séries (SE, nivel) de cada recorte.

    No ES as séries dos municípios ficam separadas: o fim de um município e o início
    do seguinte não são semanas consecutivas da mesma cadeia.
    """
    por_geocode = auditoria.set_index("geocode")
    nome_escolhido = por_geocode.loc[e1.GEOCODE_ESCOLHIDO, "municipio"]
    geocodes_es = auditoria["geocode"].tolist()
    return {
        "Serra": (mk.estimar_P(e2.contagens_municipio(GEOCODE_SERRA, dir_raw)),
                  series_nivel([GEOCODE_SERRA], dir_raw)),
        nome_escolhido: (mk.estimar_P(e2.contagens_municipio(e1.GEOCODE_ESCOLHIDO, dir_raw)),
                         series_nivel([e1.GEOCODE_ESCOLHIDO], dir_raw)),
        "ES agregado": (mk.estimar_P(e2.contagens_es(geocodes_es, dir_raw)),
                        series_nivel(geocodes_es, dir_raw)),
    }


def corridas(serie):
    """Corridas (semanas seguidas no mesmo nível) de uma série, sem as censuradas.

    Ficam de fora a primeira e a última corrida da série e as que encostam numa
    lacuna (semanas não consecutivas pelo calendário epidemiológico ou sem nível).
    """
    serie = serie[serie["nivel"].isin(e1.NIVEIS)].sort_values("SE")
    validas = []
    atual = None
    indice_anterior = None
    for se, nivel in zip(serie["SE"], serie["nivel"]):
        indice = mk.indice_semana(se)
        lacuna = indice_anterior is not None and indice != indice_anterior + 1
        if atual is not None and not lacuna and nivel == atual["nivel"]:
            atual["duracao"] += 1
        else:
            if atual is not None and not lacuna and not atual["censurada"]:
                validas.append((atual["nivel"], atual["duracao"], atual["se_inicio"]))
            atual = {"nivel": int(nivel), "duracao": 1, "se_inicio": int(se), "censurada": atual is None or lacuna}
        indice_anterior = indice
    return pd.DataFrame(validas, columns=["nivel", "duracao", "se_inicio"])


def corridas_recorte(series):
    return pd.concat([corridas(s) for s in series], ignore_index=True)


def comparar_permanencia(resultados):
    """Permanência teórica × média das corridas observadas, por recorte e nível.

    Nível sem nenhuma corrida válida fica com média e diferença vazias (NaN) e
    com a observação "sem corridas válidas".
    """
    linhas = []
    for recorte, (P, series) in resultados.items():
        teorica = mk.permanencia_media(P)
        duracoes = corridas_recorte(series)
        for k in e1.NIVEIS:
            observadas = duracoes.loc[duracoes["nivel"] == k, "duracao"]
            media = float(observadas.mean()) if len(observadas) else float("nan")
            linhas.append({
                "recorte": recorte,
                "nivel": k,
                "teorica": float(teorica[k - 1]),
                "observada": media,
                "n_corridas": len(observadas),
                "diferenca": float(teorica[k - 1]) - media,
                "observacao": "" if len(observadas) else "sem corridas válidas",
            })
    return pd.DataFrame(linhas)


def duracoes_vs_geometrica(P, series, nivel=NIVEL_ALTO, cobertura=COBERTURA_GEOMETRICA):
    """Frequência relativa observada e P(D = k) = p^(k-1) (1 - p) para k = 1, ..., k_max.

    k_max cobre a maior duração observada e pelo menos `cobertura` da geométrica.
    """
    p = P[nivel - 1, nivel - 1]
    duracoes = corridas_recorte(series).query("nivel == @nivel")["duracao"].to_numpy(dtype=int)
    k_geometrica = int(np.ceil(np.log(1 - cobertura) / np.log(p)))
    k = np.arange(1, max(k_geometrica, duracoes.max(initial=0)) + 1)
    observada = np.array([(duracoes == d).mean() if len(duracoes) else 0.0 for d in k])
    return {"k": k, "observada": observada, "geometrica": p ** (k - 1) * (1 - p), "n": len(duracoes), "p": p}


def figura_duracao_nivel4(distribuicoes, arquivo=FIG_DURACAO):
    """Barras cinza (observado) e geométrica do modelo em linha tracejada preta com marcador."""
    fig, eixos = plt.subplots(1, len(distribuicoes), figsize=(4.6 * len(distribuicoes), 4), sharey=True)
    for ax, (recorte, d) in zip(eixos, distribuicoes.items()):
        ax.bar(d["k"], d["observada"], width=0.85, color="0.7", edgecolor="0.3", linewidth=0.4,
               label="observada (corridas válidas)")
        ax.plot(d["k"], d["geometrica"], linestyle="--", marker="o", markersize=2.5, color="black",
                linewidth=0.9, label=f"geométrica, p44 = {d['p']:.4f}")
        ax.set_xlabel("Duração da corrida no nível 4 (semanas)")
        ax.set_title(f"{recorte} ({d['n']} corridas)")
        ax.grid(axis="y", color="0.88", linewidth=0.5)
        ax.legend(frameon=False, fontsize=7)
    eixos[0].set_ylabel("Frequência relativa / P(D = k)")
    fig.tight_layout()
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(arquivo, dpi=300)
    plt.close(fig)


def primeira_passagem_modelo(P):
    """M = (m_ij) por dois caminhos: mk.primeira_passagem (um sistema 3 x 3 por destino j)
    e mk.primeira_passagem_Z (Z = (I - P + 1 pi)^-1); erro de Kac m_jj = 1/pi_j e maior
    diferença absoluta entre as duas M."""
    M = mk.primeira_passagem(P)
    M_Z = mk.primeira_passagem_Z(P)
    pi = mk.pi_sistema(P)
    return {
        "M": M,
        "M_Z": M_Z,
        "pi": pi,
        "erro_kac": float(np.abs(np.diag(M) - 1 / pi).max()),
        "dif_M": float(np.abs(M - M_Z).max()),
    }


def verificar(resultado, tol=TOL_KAC, tol_concordancia=TOL_CONCORDANCIA_M):
    falhas = []
    if not resultado["erro_kac"] < tol:
        falhas.append(f"Kac falhou: max |m_jj - 1/pi_j| = {resultado['erro_kac']:.2e} >= {tol:.0e}")
    if not resultado["dif_M"] < tol_concordancia:
        falhas.append(f"M por sistemas e por Z discordam: {resultado['dif_M']:.2e} >= {tol_concordancia:.0e}")
    if np.any(resultado["M"] < 1):
        falhas.append("M tem tempo médio de primeira passagem menor que 1 semana")
    if falhas:
        raise AssertionError("; ".join(falhas))


def tempos_primeira_passagem(serie, origem, destino):
    """Semanas desde cada entrada no nível de origem até a primeira visita ao destino.

    Conta uma tentativa a cada entrada na origem (inclusive a primeira semana da série
    e a semana logo após uma lacuna, se já estiverem na origem). Descarta as tentativas
    que chegam ao fim da série sem atingir o destino e as que atravessam uma lacuna.
    """
    serie = serie[serie["nivel"].isin(e1.NIVEIS)].sort_values("SE")
    tempos = []
    pendentes = []
    indice_anterior = None
    nivel_anterior = None
    for se, nivel in zip(serie["SE"], serie["nivel"]):
        indice = mk.indice_semana(se)
        lacuna = indice_anterior is not None and indice != indice_anterior + 1
        if lacuna:
            pendentes = []
        if nivel == destino:
            tempos.extend(indice - inicio for inicio in pendentes)
            pendentes = []
        if nivel == origem and (indice_anterior is None or lacuna or nivel_anterior != origem):
            pendentes.append(indice)
        indice_anterior, nivel_anterior = indice, nivel
    return tempos


def tempos_recorte(series, origem, destino):
    return [t for s in series for t in tempos_primeira_passagem(s, origem, destino)]


def comparar_primeira_passagem(resultados, pares=((1, 4), (4, 1)), poucos=POUCOS_CASOS):
    """m_ij do modelo × média empírica e número de casos, por recorte e par (origem, destino)."""
    linhas = []
    for recorte, (P, series) in resultados.items():
        M = mk.primeira_passagem(P)
        for origem, destino in pares:
            tempos = tempos_recorte(series, origem, destino)
            linhas.append({
                "recorte": recorte,
                "passagem": f"{origem} -> {destino}",
                "m_modelo": float(M[origem - 1, destino - 1]),
                "media_empirica": float(np.mean(tempos)) if tempos else float("nan"),
                "n_casos": len(tempos),
                "aviso": "sem casos" if not tempos else (f"poucos casos (< {poucos})" if len(tempos) < poucos else ""),
            })
    return pd.DataFrame(linhas)


def nome_arquivo(recorte):
    return {"Serra": "serra", "ES agregado": "es"}.get(recorte, "escolhido")


def tabela_verificacao(modelos):
    return pd.DataFrame([{
        "recorte": recorte,
        "max_erro_kac": r["erro_kac"],
        "max_dif_M_sistemas_Z": r["dif_M"],
        "tolerancia": TOL_KAC,
        "kac_ok": r["erro_kac"] < TOL_KAC,
        "concordancia_ok": r["dif_M"] < TOL_CONCORDANCIA_M,
    } for recorte, r in modelos.items()])


def main():
    auditoria = pd.read_csv(e1.ARQ_AUDITORIA)
    resultados = recortes(auditoria)

    modelos = {}
    for recorte, (P, _) in resultados.items():
        modelos[recorte] = primeira_passagem_modelo(P)
        verificar(modelos[recorte])

    permanencia = comparar_permanencia(resultados)
    primeira_passagem = comparar_primeira_passagem(resultados)
    DIR_TABELAS.mkdir(parents=True, exist_ok=True)
    permanencia.round(CASAS).replace(-0.0, 0.0).to_csv(ARQ_PERMANENCIA, index=False)
    primeira_passagem.round(CASAS).to_csv(ARQ_PRIMEIRA_PASSAGEM, index=False)
    tabela_verificacao(modelos).to_csv(ARQ_VERIFICACAO, index=False)
    for recorte, r in modelos.items():
        e2.matriz_df(r["M"], CASAS).to_csv(DIR_TABELAS / f"e5_M_{nome_arquivo(recorte)}.csv")
    figura_duracao_nivel4({recorte: duracoes_vs_geometrica(P, series) for recorte, (P, series) in resultados.items()})

    vermelho = permanencia[permanencia["nivel"] == NIVEL_ALTO].set_index("recorte")
    passagens = primeira_passagem.set_index(["recorte", "passagem"])
    for recorte, r in modelos.items():
        print(f"{recorte}: permanência no nível 4 = {vermelho.loc[recorte, 'teorica']:.2f} (modelo) × "
              f"{vermelho.loc[recorte, 'observada']:.2f} (dados, {vermelho.loc[recorte, 'n_corridas']} corridas); "
              f"m14 = {r['M'][0, 3]:.2f} × {passagens.loc[(recorte, '1 -> 4'), 'media_empirica']:.2f} "
              f"(n = {passagens.loc[(recorte, '1 -> 4'), 'n_casos']}); "
              f"m41 = {r['M'][3, 0]:.2f} × {passagens.loc[(recorte, '4 -> 1'), 'media_empirica']:.2f} "
              f"(n = {passagens.loc[(recorte, '4 -> 1'), 'n_casos']}); "
              f"Kac {r['erro_kac']:.1e}, |M - M_Z| {r['dif_M']:.1e}")
    print(f"tabelas da Etapa 5 em {DIR_TABELAS.relative_to(RAIZ)}; figura em {FIG_DURACAO.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
# [/IA]
