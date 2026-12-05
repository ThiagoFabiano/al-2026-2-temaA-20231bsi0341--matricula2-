# [IA] Claude (Claude Opus 5.5) - 2026-12-04 - download único da população do Censo 2022 (IBGE, tabela 4709) para a Etapa 8
"""População residente dos 78 municípios do ES no Censo 2022 (IBGE/SIDRA, tabela 4709).

Executado uma única vez, como src/download.py: salva a resposta original em
data/raw/censo2022_es.json e registra a consulta em data/MANIFEST.txt.
Não faz parte de run_all.py.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

from src.download import DIR_RAW, GEOCODE_SERRA, MANIFESTO, TOTAL_MUNICIPIOS_ES, baixar, registrar_manifesto

URL_CENSO = ("https://servicodados.ibge.gov.br/api/v3/agregados/4709/periodos/2022/variaveis/93"
             "?localidades=N6[N3[32]]")
ARQ_CENSO = DIR_RAW / "censo2022_es.json"


def extrair_populacao(dados):
    """{geocode: população residente em 2022} a partir da resposta da API de agregados."""
    series = dados[0]["resultados"][0]["series"]
    return {int(s["localidade"]["id"]): int(s["serie"]["2022"]) for s in series}


def validar_populacao(populacao):
    if len(populacao) != TOTAL_MUNICIPIOS_ES:
        raise ValueError(f"esperados {TOTAL_MUNICIPIOS_ES} municípios, vieram {len(populacao)}")
    if GEOCODE_SERRA not in populacao:
        raise ValueError(f"Serra ({GEOCODE_SERRA}) não está na resposta")
    if min(populacao.values()) <= 0:
        raise ValueError("população não positiva na resposta")


def carregar_populacao(arquivo=ARQ_CENSO):
    return extrair_populacao(json.loads(Path(arquivo).read_bytes()))


def baixar_censo(arquivo=ARQ_CENSO, manifesto=MANIFESTO):
    data_hora = datetime.now().astimezone().isoformat(timespec="seconds")
    conteudo = baixar(URL_CENSO)
    populacao = extrair_populacao(json.loads(conteudo))
    validar_populacao(populacao)
    arquivo.parent.mkdir(parents=True, exist_ok=True)
    arquivo.write_bytes(conteudo)
    registrar_manifesto(manifesto, data_hora, URL_CENSO, len(populacao), arquivo)
    return populacao


def main():
    if ARQ_CENSO.exists():
        sys.exit(f"{ARQ_CENSO} já existe: o download é feito uma única vez")
    try:
        populacao = baixar_censo()
    except (RuntimeError, ValueError, KeyError) as erro:
        sys.exit(f"ERRO: {erro}")
    print(f"população do Censo 2022 de {len(populacao)} municípios salva; Serra = {populacao[GEOCODE_SERRA]}")


if __name__ == "__main__":
    main()
# [/IA]
