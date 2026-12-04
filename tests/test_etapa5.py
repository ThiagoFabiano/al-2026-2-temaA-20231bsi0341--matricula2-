# [IA] Claude (Claude Opus 5.5) - 2026-12-03 - testes da contagem de corridas da Etapa 5
import numpy as np
import pandas as pd
import pytest

from src import etapa1 as e1
from src import etapa5 as e5


def serie(semanas, niveis):
    return pd.DataFrame({"SE": semanas, "nivel": niveis})


def lista(df):
    return list(zip(df["nivel"], df["duracao"]))


def test_primeira_e_ultima_corridas_sao_censuradas():
    s = serie(range(201501, 201509), [4, 4, 1, 1, 1, 4, 4, 2])
    assert lista(e5.corridas(s)) == [(1, 3), (4, 2)]


def test_lacuna_censura_as_corridas_vizinhas():
    semanas = [201501, 201502, 201503, 201504, 201506, 201507, 201508, 201509]
    s = serie(semanas, [1, 1, 2, 2, 2, 3, 3, 1])
    assert lista(e5.corridas(s)) == [(3, 2)]


def test_virada_de_ano_com_se_53_nao_e_lacuna():
    s = serie([202051, 202052, 202053, 202101, 202102], [1, 2, 2, 2, 3])
    assert lista(e5.corridas(s)) == [(2, 3)]


def test_serie_fora_de_ordem_e_ordenada_antes():
    s = serie([201505, 201501, 201503, 201502, 201504], [3, 1, 2, 2, 3])
    assert lista(e5.corridas(s)) == [(2, 2)]


def test_comparacao_com_nivel_sem_corridas():
    P = np.array([
        [0.5, 0.0, 0.0, 0.5],
        [0.0, 0.5, 0.5, 0.0],
        [0.0, 0.5, 0.5, 0.0],
        [0.5, 0.0, 0.0, 0.5],
    ])
    s = serie(range(201501, 201509), [4, 4, 1, 1, 1, 4, 4, 2])
    tabela = e5.comparar_permanencia({"teste": (P, [s])}).set_index("nivel")
    assert tabela.loc[1, "observada"] == 3 and tabela.loc[1, "n_corridas"] == 1
    assert tabela.loc[4, "observada"] == 2 and tabela.loc[4, "diferenca"] == 0
    for k in (2, 3):
        assert tabela.loc[k, "n_corridas"] == 0
        assert np.isnan(tabela.loc[k, "observada"]) and np.isnan(tabela.loc[k, "diferenca"])
        assert tabela.loc[k, "observacao"] == "sem corridas válidas"


P_REF = np.array([
    [0.90, 0.08, 0.02, 0.00],
    [0.20, 0.65, 0.13, 0.02],
    [0.05, 0.15, 0.65, 0.15],
    [0.00, 0.05, 0.20, 0.75],
])


def test_kac_na_tabela1():
    r = e5.primeira_passagem_modelo(P_REF)
    e5.verificar(r)
    assert r["erro_kac"] < 1e-10


@pytest.fixture(scope="module")
def tempos_reais():
    auditoria = pd.DataFrame(e1.ler_municipios())
    return {recorte: e5.primeira_passagem_modelo(P) for recorte, (P, _) in e5.recortes(auditoria).items()}


def test_kac_e_concordancia_das_duas_M_nas_matrizes_reais(tempos_reais):
    assert len(tempos_reais) == 3
    for r in tempos_reais.values():
        e5.verificar(r)
        assert np.allclose(np.diag(r["M"]), 1 / r["pi"], rtol=0, atol=1e-10)
        assert np.abs(r["M"] - r["M_Z"]).max() < 1e-10


def test_verificar_levanta_erro_se_as_duas_M_discordarem():
    r = e5.primeira_passagem_modelo(P_REF)
    r["M_Z"][0, 3] += 1e-6
    r["dif_M"] = float(np.abs(r["M"] - r["M_Z"]).max())
    with pytest.raises(AssertionError, match="discordam"):
        e5.verificar(r)


def test_verificar_levanta_erro_se_kac_falhar():
    r = e5.primeira_passagem_modelo(P_REF)
    r["M"][3, 3] += 1e-6
    r["erro_kac"] = float(np.abs(np.diag(r["M"]) - 1 / r["pi"]).max())
    with pytest.raises(AssertionError, match="Kac"):
        e5.verificar(r)


def test_primeira_passagem_empirica_com_caso_censurado():
    s = serie(range(201501, 201511), [1, 1, 2, 4, 4, 1, 2, 2, 1, 3])
    assert e5.tempos_primeira_passagem(s, 1, 4) == [3]
    assert e5.tempos_primeira_passagem(s, 4, 1) == [2]


def test_primeira_passagem_empirica_com_reentrada_na_origem():
    s = serie(range(201501, 201506), [1, 2, 1, 2, 4])
    assert e5.tempos_primeira_passagem(s, 1, 4) == [4, 2]


def test_primeira_passagem_empirica_descarta_quem_atravessa_lacuna():
    semanas = [201501, 201502, 201504, 201505, 201506, 201507]
    s = serie(semanas, [1, 2, 2, 4, 1, 4])
    assert e5.tempos_primeira_passagem(s, 1, 4) == [1]
# [/IA]
