# [IA] Claude (Claude Opus 5.5) - 2026-12-03 - testes da contagem de episódios da Etapa 6
import numpy as np
import pandas as pd
import pytest

from src import etapa1 as e1
from src import etapa5 as e5
from src import etapa6 as e6
from src import markov as mk


def serie(semanas, niveis):
    return pd.DataFrame({"SE": semanas, "nivel": niveis})


def lista(df):
    return list(zip(df["se_inicio"], df["desfecho"]))


def test_episodios_da_serie_do_plano():
    s = serie(range(201501, 201511), [1, 1, 2, 2, 3, 4, 4, 1, 2, 1])
    assert lista(e6.episodios(s)) == [(201503, 4), (201509, 1)]


def test_episodio_censurado_pelo_fim_da_serie():
    s = serie(range(201501, 201508), [1, 2, 1, 1, 2, 3, 3])
    assert lista(e6.episodios(s)) == [(201502, 1)]


def test_episodio_que_atravessa_lacuna_e_descartado():
    semanas = [201501, 201502, 201503, 201505, 201506, 201507, 201508]
    s = serie(semanas, [1, 2, 3, 4, 1, 2, 4])
    assert lista(e6.episodios(s)) == [(201507, 4)]


def test_entrada_em_2_sem_vir_de_1_nao_inicia_episodio():
    s = serie(range(201501, 201507), [3, 2, 4, 4, 2, 1])
    assert e6.episodios(s).empty


def test_intervalo_wilson_5_em_10():
    # p = 0,5; z^2 = 3,8415; centro = 0,5; meia-largura = 1,96/1,38415 * sqrt(0,025 + 0,0096037) = 0,26341
    inferior, superior = e6.intervalo_wilson(5, 10)
    assert inferior == pytest.approx(0.236593, abs=1e-6)
    assert superior == pytest.approx(0.763407, abs=1e-6)


def test_intervalo_wilson_fica_em_0_1_nos_extremos():
    inferior, superior = e6.intervalo_wilson(0, 10)
    assert inferior == pytest.approx(0, abs=1e-15) and 0 < superior < 1
    inferior, superior = e6.intervalo_wilson(10, 10)
    assert 0 < inferior < 1 and superior == pytest.approx(1, abs=1e-15)
    assert all(np.isnan(e6.intervalo_wilson(0, 0)))


@pytest.fixture(scope="module")
def neumann_real():
    auditoria = pd.DataFrame(e1.ler_municipios())
    return {recorte: e6.diferencas_neumann(P) for recorte, (P, _) in e5.recortes(auditoria).items()}


def test_neumann_diminui_com_K_e_fica_pequena(neumann_real):
    assert len(neumann_real) == 3
    for d in neumann_real.values():
        assert d["raio_espectral"] < 1
        assert np.all(np.diff(d["diferencas"].to_numpy()) < 0)
        assert d["diferencas"][1000] < 1e-3


def test_resto_da_serie_e_Q_elevado_a_K_mais_1_vezes_N():
    P = np.array([
        [0.90, 0.08, 0.02, 0.00],
        [0.20, 0.65, 0.13, 0.02],
        [0.05, 0.15, 0.65, 0.15],
        [0.00, 0.05, 0.20, 0.75],
    ])
    r = mk.cadeia_absorvente(P, [1, 2, 3], [4])
    for K in (1, 10, 100):
        resto = r["N"] - mk.neumann_parcial(r["Q"], K)
        assert np.allclose(resto, np.linalg.matrix_power(r["Q"], K + 1) @ r["N"], atol=1e-10)
# [/IA]
