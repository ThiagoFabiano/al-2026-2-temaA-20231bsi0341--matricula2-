# [IA] Claude (Claude Opus 5.5) - 2026-12-02 - testes das verificações obrigatórias da Etapa 4
import numpy as np
import pandas as pd
import pytest

from src import etapa1 as e1
from src import etapa3 as e3
from src import etapa4 as e4
from src import markov as mk

P_REF = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])


@pytest.fixture(scope="module")
def resultados_reais():
    auditoria = pd.read_csv(e1.ARQ_AUDITORIA)
    return {nome: e4.analisar(mk.estimar_P(C)) for nome, (C, _) in e3.recortes(auditoria).items()}


def test_tabela1():
    r = e4.analisar(P_REF)
    assert np.allclose(np.abs(r["espectro"]), [1, 0.869971, 0.618816, 0.461213], atol=1e-6)
    assert r["meia_vida"] == pytest.approx(4.976086, abs=1e-6)
    assert r["distancias"][0, 20] == pytest.approx(0.045556, abs=1e-6)
    e4.verificar(r)


def test_traco_e_determinante_nos_dados_reais(resultados_reais):
    for r in resultados_reais.values():
        e4.verificar(r)
        assert abs(r["soma_autovalores"] - r["traco"]) < 1e-10
        assert abs(r["prod_autovalores"] - r["det"]) < 1e-10


def test_P52_tres_caminhos_concordam(resultados_reais):
    for r in resultados_reais.values():
        assert r["dif_quadrados_diag"] < 1e-10
        assert r["dif_quadrados_repeticao"] < 1e-10
        assert r["kappa1_V"] >= 1


def test_autovalor_1_dominante(resultados_reais):
    for r in resultados_reais.values():
        assert r["espectro"][0] == pytest.approx(1.0)
        assert np.all(np.abs(r["espectro"][1:]) < 1)


def test_convergencia_segue_lambda2(resultados_reais):
    # a taxa observada na cauda, (d(n+20)/d(n))^(1/20), fica perto de |lambda2|
    for r in resultados_reais.values():
        d = r["distancias"].max(axis=0)
        taxa = (d[100] / d[80]) ** (1 / 20)
        assert taxa == pytest.approx(r["lambda2"], abs=0.01)


def test_distancias_decrescem_ate_zero(resultados_reais):
    for r in resultados_reais.values():
        assert r["distancias"][:, -1].max() < 1e-5
        assert np.all(r["distancias"][:, 0] <= 2 + 1e-12)
# [/IA]
