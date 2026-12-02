# [IA] Claude Code - 2026-11-28 - testes das verificações obrigatórias da Etapa 1
import pandas as pd
import pytest

from src import etapa1 as e1


@pytest.fixture(scope="module")
def auditoria():
    return e1.elegiveis(e1.auditar_todos())


def serie(semanas, niveis, versoes=None):
    versoes = versoes or ["2023-08-20"] * len(semanas)
    return pd.DataFrame({"SE": semanas, "nivel": niveis, "versao_modelo": versoes, "pop": 1000, "casos": 1})


def test_semanas_esperadas_com_se53():
    esperadas = e1.semanas_esperadas(2015, 2025)
    assert len(esperadas) == 574
    assert 202053 in esperadas and 202553 in esperadas
    assert 201553 not in esperadas


def test_lacuna_interrompe_transicoes():
    esperadas = e1.semanas_esperadas(2020, 2020)
    df = serie([202001, 202002, 202004, 202005], [1, 2, 3, 4])
    r = e1.auditar_municipio(df, esperadas)
    assert r["transicoes_validas"] == 2
    assert r["lacunas"] == 49


def test_transicao_atravessa_se53_sem_lacuna():
    esperadas = e1.semanas_esperadas(2020, 2021)
    df = serie([202052, 202053, 202101], [1, 2, 3])
    assert e1.auditar_municipio(df, esperadas)["transicoes_validas"] == 2


def test_nivel_ausente_interrompe_transicoes():
    esperadas = e1.semanas_esperadas(2020, 2020)
    df = serie([202001, 202002, 202003, 202004], [1, None, 2, 3])
    r = e1.auditar_municipio(df, esperadas)
    assert r["transicoes_validas"] == 1
    assert r["semanas_sem_nivel"] == 1


def test_soma_das_semanas_por_nivel_igual_as_observadas():
    esperadas = e1.semanas_esperadas(2020, 2020)
    df = serie([202001, 202002, 202003, 202010], [1, 4, 4, 2])
    r = e1.auditar_municipio(df, esperadas)
    assert sum(r[f"semanas_nivel_{k}"] for k in e1.NIVEIS) == r["semanas_observadas"] == 4
    assert r["soma_niveis_igual_observadas"]


def test_semana_sem_nivel_quebra_a_soma_por_nivel():
    esperadas = e1.semanas_esperadas(2020, 2020)
    df = serie([202001, 202002, 202003], [1, None, 2])
    assert not e1.auditar_municipio(df, esperadas)["soma_niveis_igual_observadas"]


def test_duplicata_mantem_versao_mais_recente():
    df = serie([202001, 202001, 202002], [1, 3, 2], ["2023-08-20", "2024-01-25", "2023-08-20"])
    unico, duplicatas = e1.remover_duplicatas(df)
    assert duplicatas == 1
    assert unico.loc[unico["SE"] == 202001, "nivel"].item() == 3


def test_auditoria_real_soma_por_nivel(auditoria):
    auditoria = auditoria[0]
    colunas = [f"semanas_nivel_{k}" for k in e1.NIVEIS]
    assert len(auditoria) == 78
    assert (auditoria[colunas].sum(axis=1) == auditoria["semanas_observadas"]).all()
    assert auditoria["soma_niveis_igual_observadas"].all()


def test_hashes_conferem_com_manifesto():
    registros = len(e1.MANIFESTO.read_text(encoding="utf-8").splitlines()) - 1
    assert e1.conferir_manifesto() == registros


def test_hash_alterado_e_detectado(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.csv").write_text("SE,nivel\n202001,1\n")
    manifesto = tmp_path / "MANIFEST.txt"
    manifesto.write_text("data_hora\turl\tregistros\tsha256\tarquivo\nx\tx\t1\t" + "0" * 64 + "\tdata/a.csv\n")
    with pytest.raises(ValueError):
        e1.conferir_manifesto(manifesto, tmp_path)


def test_sorteio_da_conferencia_e_reprodutivel():
    serie_a = e1.carregar_serie(e1.GEOCODE_SERRA)
    primeira = e1.sortear_conferencia({"Serra": serie_a})
    segunda = e1.sortear_conferencia({"Serra": serie_a})
    assert primeira.equals(segunda)
    assert primeira["SE"].nunique() == e1.SEMANAS_CONFERIDAS


def test_escolha_exige_municipio_elegivel(auditoria):
    auditoria, candidatos = auditoria
    assert e1.registrar_escolha(auditoria, candidatos)["elegivel"].item()
    with pytest.raises(ValueError):
        e1.registrar_escolha(auditoria, candidatos, geocode=3200102)


def test_data_da_semana():
    assert str(e1.data_da_semana(202001)) == "2019-12-29"
    assert str(e1.data_da_semana(202053)) == "2020-12-27"


def test_juntar_conferencia_compara_api_e_site(tmp_path):
    sorteio = pd.DataFrame({"municipio": ["Serra", "Serra"], "SE": [201515, 201546], "nivel_api": [2, 3]})
    arquivo = tmp_path / "site.csv"
    pd.DataFrame({"municipio": ["Serra", "Serra"], "SE": [201515, 201546], "nivel_site": [2, 4],
                  "observacao": ["", "revisão"]}).to_csv(arquivo, index=False)
    juntado = e1.juntar_conferencia(sorteio, arquivo)
    assert juntado["confere"].tolist() == [True, False]
    assert e1.juntar_conferencia(sorteio, tmp_path / "nao_existe.csv")["confere"].isna().all()


def test_niveis_da_pagina():
    from src.conferencia_canal2 import niveis_da_pagina
    html = ('<script>Plotly.newPlot( "id", [{"name":"Alerta Verde","x":["2015-04-05T03:00:00"]},'
            '{"name":"Alerta Vermelho","x":["2015-04-12T03:00:00"]},{"name":"Casos","x":["2015-04-12"]}], {})</script>')
    assert niveis_da_pagina(html) == {"2015-04-05": 1, "2015-04-12": 4}
    with pytest.raises(ValueError):
        niveis_da_pagina("<html>sem gráfico</html>")


def test_notificacao_es_sinaliza_2021():
    tabela = e1.notificacao_anual_es().set_index("ano")
    assert tabela["casos_api_es"].sum() > 0
    assert tabela.loc[2021, "suspeita_falha_notificacao"]
    assert tabela["suspeita_falha_notificacao"].sum() == 1


def test_observacao_canal3_fora_da_ordem_de_grandeza():
    notificacao = pd.DataFrame({"ano": [2020, 2021], "semanas_es_sem_casos": [0, 46],
                                "suspeita_falha_notificacao": [False, True]})
    assert e1.observacao_canal3(0.99, 2020, notificacao) == ""
    assert "falha" in e1.observacao_canal3(0.009, 2021, notificacao)
    assert "investigar" in e1.observacao_canal3(0.009, 2020, notificacao)


def test_conferencia_canal3_soma_os_casos_da_api(tmp_path):
    arquivo = tmp_path / "sesa.csv"
    pd.DataFrame({"ano": [2020], "recorte": ["Serra"], "geocode": [e1.GEOCODE_SERRA], "casos_sesa": [1000],
                  "arquivo": ["x.pdf"], "pagina": [1], "tabela": ["T1"]}).to_csv(arquivo, index=False)
    r = e1.conferencia_canal3(arquivo_sesa=arquivo).iloc[0]
    serra = e1.carregar_serie(e1.GEOCODE_SERRA)
    assert r["casos_api"] == serra.loc[serra["SE"] // 100 == 2020, "casos"].sum()
    assert r["razao_api_sesa"] == round(r["casos_api"] / 1000, 4)
# [/IA]
