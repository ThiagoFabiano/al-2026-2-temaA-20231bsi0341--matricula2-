# [IA] Claude (Claude Opus 5.5) - 2026-12-04 - testes das verificações obrigatórias da Etapa 8 e da leitura do Censo 2022
import json

import numpy as np
import pandas as pd
import pytest

from src import download_censo as dc
from src import etapa1 as e1
from src import etapa2 as e2
from src import etapa8 as e8
from src import markov as mk
from src.download import GEOCODE_SERRA

C_A = np.array([[50, 4, 1, 0], [6, 30, 5, 1], [1, 4, 20, 3], [0, 1, 4, 15]])
C_B = np.array([[70, 2, 0, 1], [9, 20, 2, 0], [2, 3, 10, 2], [3, 0, 2, 25]])


@pytest.fixture(scope="module")
def auditoria():
    return pd.read_csv(e1.ARQ_AUDITORIA)


@pytest.fixture(scope="module")
def ordem_serra():
    serie = e1.carregar_serie(GEOCODE_SERRA)
    return e8.analisar_ordem(serie, mk.estimar_P(e2.contagens_municipio(GEOCODE_SERRA)))


def test_g2_duas_implementacoes_concordam():
    g2, gl = e8.g2_homogeneidade([C_A, C_B])
    g2_sp, gl_sp = e8.g2_scipy([C_A, C_B])
    assert g2 == pytest.approx(g2_sp, abs=1e-8)
    assert gl == gl_sp


def test_g2_zero_quando_grupos_sao_proporcionais():
    g2, gl = e8.g2_homogeneidade([C_A, 3 * C_A])
    assert g2 == pytest.approx(0.0, abs=1e-10)
    assert gl == int(((C_A > 0).sum(axis=1) - 1).sum())


def test_graus_de_liberdade_contam_entradas_positivas():
    _, gl = e8.g2_homogeneidade([C_A, C_B])
    agregada = C_A + C_B
    assert gl == int(((agregada > 0).sum(axis=1) - 1).sum())


def test_semestres_somam_o_ES(auditoria):
    geocodes = auditoria["geocode"].tolist()[:5]
    A, B = e8.contagens_semestrais(geocodes)
    assert np.array_equal(A + B, e2.contagens_es(geocodes))


def test_matriz_16_estocastica_e_com_estrutura(ordem_serra):
    P16 = ordem_serra["P16"]
    assert P16.shape == (16, 16)
    assert mk.eh_estocastica(P16)
    assert e8.estrutura_ok(P16)


def test_estrutura_detecta_transicao_invalida(ordem_serra):
    P16 = ordem_serra["P16"].copy()
    P16[e8.estado(0, 0), e8.estado(2, 2)] = 0.01  # (1,1) -> (3,3) não existe
    assert not e8.estrutura_ok(P16)


def test_pi16_dois_caminhos_e_marginal(ordem_serra):
    assert np.abs(ordem_serra["pi16"] - ordem_serra["pi16_potencias"]).sum() < 1e-10
    assert ordem_serra["pi16"].sum() == pytest.approx(1.0)
    assert ordem_serra["marginal"].sum() == pytest.approx(1.0)
    # as duas marginais de pi16 (em X_t-1 e em X_t) coincidem numa cadeia estacionária
    pi = ordem_serra["pi16"].reshape(4, 4)
    assert np.allclose(pi.sum(axis=0), pi.sum(axis=1), atol=1e-10)


def test_log_verossimilhanca_ordem2_maior_ou_igual(ordem_serra):
    assert ordem_serra["l2"] >= ordem_serra["l1"] - 1e-9
    assert ordem_serra["n"] == int(ordem_serra["T"].sum())


def test_ordem2_reduz_a_ordem1_quando_nao_ha_memoria():
    # trincas geradas por uma cadeia de 1ª ordem exata: n_ijk proporcional a n_ij * p_jk
    P = np.array([[0.8, 0.2, 0, 0], [0.3, 0.5, 0.2, 0], [0, 0.3, 0.4, 0.3], [0, 0, 0.5, 0.5]])
    W = 1000.0 * (P > 0)  # contagens dos pares (i, j) possíveis
    T = np.einsum("ij,jk->ijk", W, P)
    lv = e8.log_verossimilhancas(T)
    assert lv["l2"] == pytest.approx(lv["l1"], abs=1e-6)


def test_leitura_do_censo(tmp_path):
    series = [{"localidade": {"id": str(3200000 + i), "nome": f"M{i} - ES"}, "serie": {"2022": str(1000 + i)}}
              for i in range(77)]
    series.append({"localidade": {"id": str(GEOCODE_SERRA), "nome": "Serra - ES"}, "serie": {"2022": "520653"}})
    arquivo = tmp_path / "censo.json"
    arquivo.write_text(json.dumps([{"id": "93", "resultados": [{"classificacoes": [], "series": series}]}]))
    populacao = dc.carregar_populacao(arquivo)
    dc.validar_populacao(populacao)
    assert populacao[GEOCODE_SERRA] == 520653


def test_municipios_elegiveis(auditoria):
    municipios, _ = e8.analisar_municipios(auditoria)
    assert len(municipios) == int(auditoria["elegivel"].sum())
    assert municipios["primitiva"].all()
    assert set([GEOCODE_SERRA, e1.GEOCODE_ESCOLHIDO]) <= set(municipios["geocode"])
    assert municipios["pi_4"].is_monotonic_decreasing
    assert ((municipios["pi_4"] > 0) & (municipios["pi_4"] < 1)).all()
# [/IA]
