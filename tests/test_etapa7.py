# [IA] Claude (Claude Opus 5.5) - 2026-12-04 - testes das verificações obrigatórias da Etapa 7
import numpy as np
import pandas as pd
import pytest

from src import etapa1 as e1
from src import etapa7 as e7
from src import markov as mk

P_REF = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])


@pytest.fixture(scope="module")
def resultados():
    auditoria = pd.read_csv(e1.ARQ_AUDITORIA)
    return {nome: e7.avaliar(serie) for nome, serie in e7.recortes(auditoria).items()}


def test_brier_e_log_score_feitos_a_mao():
    prev = np.array([[0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    observados = [1, 4]
    # ||(0.5,0.5,0,0)-(1,0,0,0)||² = 0.5 ; ||(0,0,0,1)-(0,0,0,1)||² = 0
    assert e7.brier(prev, observados) == pytest.approx(0.25)
    assert e7.log_score(prev, observados) == pytest.approx(-(np.log(0.5) + np.log(1.0)) / 2)


def test_log_score_usa_piso():
    prev = np.array([[1.0, 0.0, 0.0, 0.0]])
    assert e7.log_score(prev, [4]) == pytest.approx(-np.log(1e-6))


@pytest.mark.parametrize("metodo", e7.METODOS)
@pytest.mark.parametrize("h", e7.HORIZONTES)
def test_cada_previsao_soma_1(metodo, h):
    pi = mk.pi_sistema(P_REF)
    prev = e7.previsoes(P_REF, pi, [1, 2, 3, 4, 4, 1], h, metodo)
    assert np.allclose(prev.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(prev >= 0)


def test_previsao_markov_eh_linha_de_P_h():
    prev = e7.previsoes(P_REF, mk.pi_sistema(P_REF), [1], 4, "cadeia de Markov")
    assert np.allclose(prev[0], [0.728667, 0.172331, 0.077617, 0.021385], atol=1e-6)  # e1 P^4 da Tabela 1


def test_pares_respeitam_calendario_e_lacunas():
    teste = pd.DataFrame({"SE": [202301, 202302, 202303, 202305], "nivel": [1, 2, 3, 4]})
    pares = e7.pares_teste(teste, 2)
    # 202301 -> 202303 e 202303 -> 202305 (202304 ausente não importa: a previsão só usa X_t)
    assert pares[["SE_origem", "SE_alvo"]].values.tolist() == [[202301, 202303], [202303, 202305]]


def test_sem_vazamento_do_teste_para_o_treino(resultados):
    for r in resultados.values():
        e7.verificar(r)
        assert r["max_se_treino"] // 100 <= 2022
        assert r["min_se_teste"] // 100 >= 2023
        assert (r["treino"]["SE"] // 100).max() <= 2022


def test_mudar_o_teste_nao_muda_P_treino(resultados):
    auditoria = pd.read_csv(e1.ARQ_AUDITORIA)
    serie = e7.recortes(auditoria)["Serra"].copy()
    alterada = serie.copy()
    alterada.loc[alterada["SE"] // 100 >= 2023, "nivel"] = 4
    assert np.array_equal(e7.avaliar(serie)["P"], e7.avaliar(alterada)["P"])


def test_tabela_tem_todos_os_horizontes_e_metodos(resultados):
    for r in resultados.values():
        p = r["pontuacoes"]
        assert set(p["h"]) == set(e7.HORIZONTES)
        assert set(p["metodo"]) == set(e7.METODOS)
        assert len(p) == len(e7.HORIZONTES) * len(e7.METODOS)
# [/IA]
