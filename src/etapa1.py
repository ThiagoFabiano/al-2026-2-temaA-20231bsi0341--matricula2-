# [IA] Claude Code - 2026-11-28 - Etapa 1: conferência do manifesto, auditoria dos 78 municípios e elegibilidade do segundo município
import json
from datetime import timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import markov as mk
from src.download import GEOCODE_SERRA, sha256

RAIZ = Path(__file__).resolve().parent.parent
DIR_RAW = RAIZ / "data" / "raw"
MANIFESTO = RAIZ / "data" / "MANIFEST.txt"
ARQ_AUDITORIA = RAIZ / "results" / "e1_auditoria.csv"
ARQ_ELEGIVEIS = RAIZ / "results" / "tabelas" / "e1_elegiveis.csv"
ARQ_ESCOLHA = RAIZ / "results" / "tabelas" / "e1_municipio_escolhido.csv"
ARQ_CONFERENCIA = RAIZ / "results" / "tabelas" / "e1_conferencia_canal2.csv"
ARQ_CONFERENCIA_SITE = RAIZ / "data" / "conferencia_canal2_site.csv"
ARQ_SESA = RAIZ / "data" / "conferencia_canal3_sesa.csv"
ARQ_CANAL3 = RAIZ / "results" / "tabelas" / "e1_conferencia_canal3.csv"
GEOCODE_ES = 32
ARQ_CASOS_ANUAIS = RAIZ / "results" / "tabelas" / "e1_casos_anuais_serra.csv"
ARQ_NOTIFICACAO_ES = RAIZ / "results" / "tabelas" / "e1_notificacao_anual_es.csv"
ARQ_FRACAO_ALTA = RAIZ / "results" / "tabelas" / "e1_fracao_nivel3_ano.csv"
FIG_SERIE_SERRA = RAIZ / "results" / "figuras" / "e1_serie_serra.png"
FIG_MAPA_CALOR = RAIZ / "results" / "figuras" / "e1_mapa_nivel3_ano.png"

GEOCODE_ESCOLHIDO = 3203205
SEMENTE = 2026
SEMANAS_CONFERIDAS = 10

ANO_INICIO = 2015
ANO_FIM = 2025
NIVEIS = (1, 2, 3, 4)
MIN_SEMANAS_NIVEL = 5
MIN_TRANSICOES = 400
# razão API/Sesa fora deste intervalo indica ordem de grandeza diferente (Canal 3)
RAZAO_ORDEM_GRANDEZA = (0.1, 10.0)


def conferir_manifesto(manifesto=MANIFESTO, raiz=RAIZ):
    registros = pd.read_csv(manifesto, sep="\t")
    divergentes = [
        arquivo
        for arquivo, hash_registrado in zip(registros["arquivo"], registros["sha256"])
        if not (Path(raiz) / arquivo).exists() or sha256(Path(raiz) / arquivo) != hash_registrado
    ]
    if divergentes:
        raise ValueError(f"arquivos ausentes ou com hash diferente do manifesto: {divergentes}")
    return len(registros)


def semanas_esperadas(ano_inicio=ANO_INICIO, ano_fim=ANO_FIM):
    return [
        ano * 100 + semana
        for ano in range(ano_inicio, ano_fim + 1)
        for semana in range(1, mk.semanas_no_ano(ano) + 1)
    ]


def carregar_municipio(geocode, dir_raw=DIR_RAW):
    return pd.read_csv(
        Path(dir_raw) / f"{geocode}.csv", usecols=["SE", "nivel", "versao_modelo", "pop", "casos", "casprov"]
    )


def carregar_serie(geocode, dir_raw=DIR_RAW):
    df = carregar_municipio(geocode, dir_raw)
    return remover_duplicatas(df[df["SE"].isin(semanas_esperadas())])[0]


def data_da_semana(se):
    ano, semana = divmod(int(se), 100)
    return mk.inicio_ano_epidemiologico(ano) + timedelta(weeks=semana - 1)


def remover_duplicatas(df):
    """Critério para registros duplicados (mesmo município e mesma SE): mantém o de
    versao_modelo mais recente, isto é, a estimativa mais atual do InfoDengue."""
    ordenado = df.sort_values(["SE", "versao_modelo"], kind="stable")
    unico = ordenado.drop_duplicates(subset="SE", keep="last")
    return unico.sort_values("SE").reset_index(drop=True), len(df) - len(unico)


def transicoes_pelo_calendario(df, esperadas):
    serie = df.set_index("SE")["nivel"].where(df.set_index("SE")["nivel"].isin(NIVEIS))
    serie = serie.reindex(esperadas)
    return int((serie.notna() & serie.shift(-1).notna()).sum())


def auditar_municipio(df, esperadas):
    df = df[df["SE"].isin(esperadas)]
    unico, duplicatas = remover_duplicatas(df)

    observadas = len(unico)
    por_nivel = {f"semanas_nivel_{k}": int((unico["nivel"] == k).sum()) for k in NIVEIS}
    sem_nivel = int((~unico["nivel"].isin(NIVEIS)).sum())

    C = mk.contar_transicoes(unico["SE"].to_numpy(), unico["nivel"].to_numpy())
    transicoes = int(C.sum())
    if transicoes != transicoes_pelo_calendario(unico, esperadas):
        raise AssertionError("contagem de transições difere da contagem pelo calendário completo")

    versoes = sorted(unico["versao_modelo"].dropna().astype(str).unique())
    return {
        "semanas_esperadas": len(esperadas),
        "semanas_observadas": observadas,
        "lacunas": len(esperadas) - observadas,
        "duplicatas": duplicatas,
        "transicoes_validas": transicoes,
        **por_nivel,
        "semanas_sem_nivel": sem_nivel,
        "soma_niveis_igual_observadas": sum(por_nivel.values()) == observadas,
        "semanas_casos_zero": int((unico["casos"] == 0).sum()),
        "n_versoes_modelo": len(versoes),
        "versoes_modelo": ";".join(versoes),
    }


def ler_municipios(dir_raw=DIR_RAW):
    dados = json.loads((Path(dir_raw) / "municipios_es.json").read_bytes())
    return [
        {
            "geocode": m["id"],
            "municipio": m["nome"],
            "regiao_intermediaria": m["regiao-imediata"]["regiao-intermediaria"]["nome"],
            "regiao_imediata": m["regiao-imediata"]["nome"],
        }
        for m in dados
    ]


def auditar_todos(dir_raw=DIR_RAW):
    esperadas = semanas_esperadas()
    linhas = []
    for municipio in ler_municipios(dir_raw):
        df = carregar_municipio(municipio["geocode"], dir_raw)
        populacao = int(df.sort_values("SE")["pop"].dropna().iloc[-1]) if df["pop"].notna().any() else np.nan
        linhas.append({**municipio, "populacao": populacao, **auditar_municipio(df, esperadas)})
    return pd.DataFrame(linhas)


def elegiveis(auditoria):
    colunas_nivel = [f"semanas_nivel_{k}" for k in NIVEIS]
    auditoria = auditoria.assign(
        min_semanas_nivel=auditoria[colunas_nivel].min(axis=1),
        elegivel=(auditoria[colunas_nivel].min(axis=1) >= MIN_SEMANAS_NIVEL)
        & (auditoria["transicoes_validas"] >= MIN_TRANSICOES),
    )
    candidatos = auditoria[auditoria["elegivel"] & (auditoria["geocode"] != GEOCODE_SERRA)]
    colunas = ["geocode", "municipio", "regiao_intermediaria", "regiao_imediata", "populacao",
               "transicoes_validas", *colunas_nivel, "min_semanas_nivel"]
    return auditoria, candidatos.sort_values("populacao", ascending=False)[colunas].reset_index(drop=True)


def registrar_escolha(auditoria, candidatos, geocode=GEOCODE_ESCOLHIDO):
    if geocode not in set(candidatos["geocode"]):
        raise ValueError(f"município {geocode} não atende aos critérios de elegibilidade")
    linha = auditoria[auditoria["geocode"] == geocode].iloc[0]
    return pd.DataFrame([{
        "geocode": geocode,
        "municipio": linha["municipio"],
        "regiao_imediata": linha["regiao_imediata"],
        "populacao": linha["populacao"],
        "transicoes_validas": linha["transicoes_validas"],
        "criterio_transicoes": f">= {MIN_TRANSICOES}",
        "min_semanas_nivel": linha["min_semanas_nivel"],
        "criterio_semanas_nivel": f">= {MIN_SEMANAS_NIVEL}",
        "elegivel": bool(linha["elegivel"]),
        "tentativas_descartadas": "nenhuma",
    }])


def sortear_conferencia(series, n=SEMANAS_CONFERIDAS, semente=SEMENTE):
    esperadas = np.array(semanas_esperadas())
    rng = np.random.default_rng(semente)
    sorteadas = np.sort(rng.choice(esperadas, size=n, replace=False))
    linhas = []
    for nome, serie in series.items():
        por_semana = serie.set_index("SE")
        for se in sorteadas:
            linhas.append({
                "municipio": nome,
                "SE": int(se),
                "inicio_semana": data_da_semana(se).isoformat(),
                "nivel_api": int(por_semana.loc[se, "nivel"]),
                "versao_modelo": por_semana.loc[se, "versao_modelo"],
            })
    return pd.DataFrame(linhas)


def juntar_conferencia(sorteio, arquivo_site=ARQ_CONFERENCIA_SITE):
    if not Path(arquivo_site).exists():
        return sorteio.assign(nivel_site=pd.NA, confere=pd.NA, observacao="")
    site = pd.read_csv(arquivo_site, usecols=["municipio", "SE", "nivel_site", "observacao"], dtype={"observacao": str})
    juntado = sorteio.merge(site, on=["municipio", "SE"], how="left", validate="one_to_one")
    juntado["observacao"] = juntado["observacao"].fillna("")
    return juntado.assign(confere=juntado["nivel_site"] == juntado["nivel_api"])[
        [*sorteio.columns, "nivel_site", "confere", "observacao"]
    ]


def casos_anuais(serie):
    anos = serie["SE"] // 100
    return serie.groupby(anos)[["casos", "casprov"]].sum().rename_axis("ano").reset_index()


def notificacao_anual_es(dir_raw=DIR_RAW):
    """Casos da API somados nos 78 municípios, por ano, e semanas em que o ES inteiro
    não teve nenhum caso. Semana estadual com zero casos indica falha de notificação
    na fonte (não ausência de dengue): nessas semanas o nível 1 é um artefato."""
    total = None
    for municipio in ler_municipios(dir_raw):
        casos = carregar_serie(municipio["geocode"], dir_raw).set_index("SE")["casos"]
        total = casos if total is None else total.add(casos)
    anos = total.index // 100
    tabela = pd.DataFrame({
        "casos_api_es": total.groupby(anos).sum(),
        "semanas_es_sem_casos": (total == 0).groupby(anos).sum(),
    }).rename_axis("ano").reset_index()
    tabela["suspeita_falha_notificacao"] = tabela["semanas_es_sem_casos"] > 0
    return tabela


def observacao_canal3(razao, ano, notificacao):
    if RAZAO_ORDEM_GRANDEZA[0] <= razao <= RAZAO_ORDEM_GRANDEZA[1]:
        return ""
    linha = notificacao[notificacao["ano"] == ano]
    if not linha.empty and linha["suspeita_falha_notificacao"].item():
        semanas = int(linha["semanas_es_sem_casos"].item())
        return (f"API quase sem notificações no ano ({semanas} semanas com zero casos no ES inteiro): "
                "falha de alimentação da fonte, não ausência de dengue; níveis do ano não refletem a epidemia")
    return "ordem de grandeza diferente; investigar"


def conferencia_canal3(dir_raw=DIR_RAW, arquivo_sesa=ARQ_SESA):
    sesa = pd.read_csv(arquivo_sesa)
    geocodes_es = [m["geocode"] for m in ler_municipios(dir_raw)]
    notificacao = notificacao_anual_es(dir_raw)
    linhas = []
    for linha in sesa.itertuples():
        geocodes = geocodes_es if linha.geocode == GEOCODE_ES else [linha.geocode]
        series = [carregar_serie(g, dir_raw) for g in geocodes]
        casos = sum(int(s.loc[s["SE"] // 100 == linha.ano, "casos"].sum()) for s in series)
        casprov = sum(int(s.loc[s["SE"] // 100 == linha.ano, "casprov"].sum()) for s in series)
        linhas.append({
            "ano": linha.ano,
            "recorte": linha.recorte,
            "casos_api": casos,
            "casprov_api": casprov,
            "casos_sesa": linha.casos_sesa,
            "razao_api_sesa": round(casos / linha.casos_sesa, 4),
            "ordem_grandeza_confere": RAZAO_ORDEM_GRANDEZA[0] <= casos / linha.casos_sesa <= RAZAO_ORDEM_GRANDEZA[1],
            "observacao": observacao_canal3(casos / linha.casos_sesa, linha.ano, notificacao),
            "fonte_sesa": f"{linha.arquivo}, p. {linha.pagina}, {linha.tabela}",
        })
    return pd.DataFrame(linhas)


def fracao_nivel_alto(dir_raw=DIR_RAW, limiar=3):
    fracoes = {}
    for municipio in ler_municipios(dir_raw):
        serie = carregar_serie(municipio["geocode"], dir_raw)
        fracoes[municipio["municipio"]] = (serie["nivel"] >= limiar).groupby(serie["SE"] // 100).mean()
    return pd.DataFrame(fracoes).T.rename_axis("municipio")


def figura_serie_serra(serie, arquivo=FIG_SERIE_SERRA):
    datas = [data_da_semana(se) for se in serie["SE"]]
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.step(datas, serie["nivel"], where="post", color="black", linewidth=0.8)
    ax.set_yticks(NIVEIS, ["1 verde", "2 amarelo", "3 laranja", "4 vermelho"])
    ax.set_ylim(0.5, 4.5)
    ax.set_xlabel("Semana epidemiológica (início)")
    ax.set_ylabel("Nível de alerta")
    ax.set_title("Serra (3205002): nível de alerta semanal, 2015–2025")
    ax.grid(axis="y", color="0.85", linewidth=0.5)
    fig.tight_layout()
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(arquivo, dpi=300)
    plt.close(fig)


def figura_mapa_calor(fracoes, arquivo=FIG_MAPA_CALOR):
    fig, ax = plt.subplots(figsize=(8, 16))
    imagem = ax.imshow(fracoes.to_numpy(), cmap="Greys", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(fracoes.shape[1]), fracoes.columns)
    ax.set_yticks(range(fracoes.shape[0]), fracoes.index, fontsize=6)
    ax.set_xlabel("Ano")
    ax.set_title("Fração de semanas em nível ≥ 3 por município e ano")
    fig.colorbar(imagem, ax=ax, fraction=0.04, label="Fração de semanas em nível ≥ 3")
    fig.tight_layout()
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(arquivo, dpi=300)
    plt.close(fig)


def main():
    arquivos = conferir_manifesto()
    print(f"manifesto conferido: {arquivos} arquivos com SHA-256 igual ao registrado")

    auditoria, candidatos = elegiveis(auditar_todos())
    if not auditoria["soma_niveis_igual_observadas"].all():
        falhas = auditoria.loc[~auditoria["soma_niveis_igual_observadas"], "municipio"].tolist()
        raise AssertionError(f"soma das semanas por nível difere das semanas observadas: {falhas}")
    ARQ_AUDITORIA.parent.mkdir(parents=True, exist_ok=True)
    ARQ_ELEGIVEIS.parent.mkdir(parents=True, exist_ok=True)
    auditoria.to_csv(ARQ_AUDITORIA, index=False)
    candidatos.to_csv(ARQ_ELEGIVEIS, index=False)
    escolha = registrar_escolha(auditoria, candidatos)
    escolha.to_csv(ARQ_ESCOLHA, index=False)

    serra = carregar_serie(GEOCODE_SERRA)
    escolhido = carregar_serie(GEOCODE_ESCOLHIDO)
    nome_escolhido = escolha["municipio"].item()
    conferencia = juntar_conferencia(sortear_conferencia({"Serra": serra, nome_escolhido: escolhido}))
    conferencia.to_csv(ARQ_CONFERENCIA, index=False)
    casos_anuais(serra).to_csv(ARQ_CASOS_ANUAIS, index=False)
    canal3 = conferencia_canal3()
    canal3.to_csv(ARQ_CANAL3, index=False)
    notificacao = notificacao_anual_es()
    notificacao.to_csv(ARQ_NOTIFICACAO_ES, index=False)
    fracoes = fracao_nivel_alto()
    fracoes.to_csv(ARQ_FRACAO_ALTA)
    figura_serie_serra(serra)
    figura_mapa_calor(fracoes)

    linha_serra = auditoria[auditoria["geocode"] == GEOCODE_SERRA].iloc[0]
    print(f"auditoria de {len(auditoria)} municípios salva em {ARQ_AUDITORIA.relative_to(RAIZ)}")
    print(f"Serra: {linha_serra['transicoes_validas']} transições válidas, elegível = {bool(linha_serra['elegivel'])}")
    print(f"{len(candidatos)} municípios elegíveis além de Serra; escolhido: {nome_escolhido} ({GEOCODE_ESCOLHIDO})")
    conferidas = conferencia["confere"].notna().sum()
    print(f"conferência do Canal 2 (semente {SEMENTE}): {int(conferencia['confere'].sum()) if conferidas else 0}"
          f" de {conferidas} semanas conferidas iguais ao site, em {ARQ_CONFERENCIA.relative_to(RAIZ)}")
    print(f"conferência do Canal 3 (API x boletins da Sesa) em {ARQ_CANAL3.relative_to(RAIZ)}")
    suspeitos = notificacao.loc[notificacao["suspeita_falha_notificacao"], "ano"].tolist()
    print(f"anos com semanas sem nenhum caso no ES (suspeita de falha de notificação): {suspeitos}")


if __name__ == "__main__":
    main()
# [/IA]
