# [IA] Claude Code - 2026-11-28 - testes das verificações obrigatórias da Etapa 2
import numpy as np
import pytest

from src import etapa1 as e1
from src import etapa2 as e2
from src import markov as mk
from src.download import GEOCODE_SERRA


@pytest.fixture(scope="module")
def auditoria():
    return e1.auditar_todos()


C_PEQUENA = np.array([
    [8, 2, 0, 0],
    [1, 3, 1, 0],
    [0, 1, 2, 1],
    [1, 0, 0, 4],
])


def test_estimacao_por_maxima_verossimilhanca():
    r = e2.estimar(C_PEQUENA)
    assert r["P"][0, 0] == pytest.approx(8 / 10)
    assert r["P"][2, 3] == pytest.approx(1 / 4)
    assert r["P"][0, 2] == 0


def test_laplace_preenche_zeros_e_continua_estocastica():
    r = e2.estimar(C_PEQUENA, alpha=0.5)
    assert r["P_alpha"][0, 2] == pytest.approx(0.5 / (10 + 4 * 0.5))
    assert np.all(r["P_alpha"] > 0)
    assert mk.eh_estocastica(r["P_alpha"])


def test_verificar_detecta_soma_de_c_diferente():
    r = e2.estimar(C_PEQUENA)
    assert e2.verificar(r, C_PEQUENA.sum())["soma_C"] == 24
    with pytest.raises(AssertionError):
        e2.verificar(r, 23)


def test_dados_reais_estocasticas_e_soma_de_c(auditoria):
    auditoria = auditoria.set_index("geocode")
    for geocode in (GEOCODE_SERRA, e1.GEOCODE_ESCOLHIDO):
        r = e2.estimar(e2.contagens_municipio(geocode))
        assert np.all(r["P"] >= 0)
        assert np.abs(r["P"].sum(axis=1) - 1).max() < 1e-12
        assert r["C"].sum() == auditoria.loc[geocode, "transicoes_validas"]


def test_es_agregado_e_soma_das_contagens(auditoria):
    C_es = e2.contagens_es(auditoria["geocode"])
    assert C_es.sum() == auditoria["transicoes_validas"].sum()
    r = e2.estimar(C_es)
    assert mk.eh_estocastica(r["P"])
    assert mk.eh_estocastica(r["P_alpha"])
# [/IA]
