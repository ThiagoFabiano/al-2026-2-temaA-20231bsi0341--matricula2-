# [IA] Claude (Claude Opus 5.5) - 2026-12-02 - testes das verificações obrigatórias da Etapa 3
import numpy as np
import pandas as pd
import pytest

from src import etapa1 as e1
from src import etapa3 as e3
from src import markov as mk

P_REF = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])
PI_REF = np.array([0.498970, 0.205954, 0.174125, 0.120951])


@pytest.fixture(scope="module")
def resultados_reais():
    auditoria = pd.read_csv(e1.ARQ_AUDITORIA)
    return {nome: e3.analisar(mk.estimar_P(C), semanas) for nome, (C, semanas) in e3.recortes(auditoria).items()}


def test_tabela1_pelos_cinco_caminhos():
    r = e3.analisar(P_REF, [1, 1, 1, 1])
    for pi, _ in r["metodos"].values():
        assert np.allclose(pi, PI_REF, atol=1e-6)
    assert r["menor_k"] == 2
    assert r["wielandt"] == 10


def test_metodos_concordam_nos_dados_reais(resultados_reais):
    assert len(resultados_reais) == 3
    for r in resultados_reais.values():
        e3.verificar(r)  # levanta erro se a concordância passar de 1e-10
        assert r["max_discrepancia"] < 1e-10


def test_residuo_pequeno_nos_dados_reais(resultados_reais):
    for r in resultados_reais.values():
        assert max(r["residuos"].values()) < 1e-10


def test_iteracoes_coerentes_com_lambda2(resultados_reais):
    # o número de iterações não passa da previsão ln(tol)/ln|lambda2| com folga de 20%
    for r in resultados_reais.values():
        iteracoes = [i for _, i in r["metodos"].values() if not np.isnan(i)]
        assert max(iteracoes) <= 1.2 * r["iteracoes_previstas"]


def test_frequencia_empirica_eh_distribuicao(resultados_reais):
    for r in resultados_reais.values():
        assert r["empirica"].sum() == pytest.approx(1.0)
        assert np.all(r["empirica"] >= 0)


def test_verificar_detecta_discordancia():
    r = e3.analisar(P_REF, [1, 1, 1, 1])
    r["max_discrepancia"] = 1e-6
    with pytest.raises(AssertionError):
        e3.verificar(r)


def test_verificar_detecta_matriz_nao_primitiva():
    ciclo = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]], dtype=float)
    r = {"max_discrepancia": 0.0, "menor_k": mk.menor_k_positiva(ciclo),
         "metodos": {"sistema linear": (np.full(4, 0.25), np.nan)}}
    with pytest.raises(AssertionError):
        e3.verificar(r)
# [/IA]
