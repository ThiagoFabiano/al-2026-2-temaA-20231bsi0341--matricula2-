# [IA] Claude Code - 2026-11-19 - download da lista de municípios do ES (IBGE) com registro no manifesto
import hashlib
import io
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

RAIZ = Path(__file__).resolve().parent.parent
DIR_RAW = RAIZ / "data" / "raw"
MANIFESTO = RAIZ / "data" / "MANIFEST.txt"

URL_MUNICIPIOS = "https://servicodados.ibge.gov.br/api/v1/localidades/estados/32/municipios"
TOTAL_MUNICIPIOS_ES = 78
GEOCODE_SERRA = 3205002

URL_INFODENGUE = (
    "https://info.dengue.mat.br/api/alertcity?geocode={g}&disease=dengue"
    "&format=csv&ew_start=1&ew_end=53&ey_start={a}&ey_end={b}"
)
ANO_INICIO = 2015
ANO_FIM = 2025
COLUNAS_ESSENCIAIS = ("SE", "nivel", "versao_modelo")
PAUSA = 1.0
TENTATIVAS = 3


def baixar(url, timeout=60):
    try:
        resposta = requests.get(url, timeout=timeout)
        resposta.raise_for_status()
    except requests.exceptions.RequestException as erro:
        raise RuntimeError(f"falha ao acessar {url}: {erro}") from erro
    return resposta.content


def sha256(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(65536), b""):
            h.update(bloco)
    return h.hexdigest()


def registrar_manifesto(manifesto, data_hora, url, registros, arquivo):
    novo = not manifesto.exists()
    manifesto.parent.mkdir(parents=True, exist_ok=True)
    with open(manifesto, "a", encoding="utf-8") as f:
        if novo:
            f.write("data_hora\turl\tregistros\tsha256\tarquivo\n")
        relativo = os.path.relpath(arquivo, manifesto.parent.parent)
        f.write(f"{data_hora}\t{url}\t{registros}\t{sha256(arquivo)}\t{relativo}\n")


def extrair_municipios(dados):
    return [(str(m["id"]), m["nome"]) for m in dados]


def validar_municipios(municipios):
    if len(municipios) != TOTAL_MUNICIPIOS_ES:
        raise ValueError(f"esperados {TOTAL_MUNICIPIOS_ES} municípios, vieram {len(municipios)}")
    codigos = [codigo for codigo, _ in municipios]
    invalidos = [c for c in codigos if len(c) != 7 or not c.isdigit()]
    if invalidos:
        raise ValueError(f"códigos IBGE que não têm 7 dígitos: {invalidos}")
    if str(GEOCODE_SERRA) not in codigos:
        raise ValueError(f"código de Serra ({GEOCODE_SERRA}) não está na lista")


def baixar_municipios(dir_raw=DIR_RAW, manifesto=MANIFESTO):
    dir_raw = Path(dir_raw)
    manifesto = Path(manifesto)
    data_hora = datetime.now().astimezone().isoformat(timespec="seconds")
    conteudo = baixar(URL_MUNICIPIOS)

    dir_raw.mkdir(parents=True, exist_ok=True)
    arquivo = dir_raw / "municipios_es.json"
    arquivo.write_bytes(conteudo)

    try:
        dados = json.loads(conteudo)
    except json.JSONDecodeError as erro:
        raise ValueError(f"resposta do IBGE não é um JSON válido: {erro}") from erro

    registrar_manifesto(manifesto, data_hora, URL_MUNICIPIOS, len(dados), arquivo)

    municipios = extrair_municipios(dados)
    validar_municipios(municipios)
    return municipios
# [/IA]


# [IA] Claude Code - 2026-11-28 - download dos dados de dengue do InfoDengue dos 78 municípios com registro no manifesto
def carregar_municipios(dir_raw=DIR_RAW, manifesto=MANIFESTO):
    arquivo = Path(dir_raw) / "municipios_es.json"
    if not arquivo.exists():
        return baixar_municipios(dir_raw, manifesto)
    municipios = extrair_municipios(json.loads(arquivo.read_bytes()))
    validar_municipios(municipios)
    return municipios


def baixar_com_tentativas(url, tentativas=TENTATIVAS, pausa=PAUSA):
    for tentativa in range(1, tentativas + 1):
        try:
            return baixar(url)
        except RuntimeError:
            if tentativa == tentativas:
                raise
            time.sleep(pausa * 2 ** tentativa)


def ler_csv_infodengue(conteudo):
    try:
        df = pd.read_csv(io.BytesIO(conteudo))
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as erro:
        raise ValueError(f"resposta do InfoDengue não é um CSV válido: {erro}") from erro
    faltando = [c for c in COLUNAS_ESSENCIAIS if c not in df.columns]
    if faltando:
        raise ValueError(f"colunas essenciais ausentes na resposta: {faltando}")
    return df


def baixar_infodengue_municipio(geocode, dir_raw=DIR_RAW, manifesto=MANIFESTO):
    url = URL_INFODENGUE.format(g=geocode, a=ANO_INICIO, b=ANO_FIM)
    data_hora = datetime.now().astimezone().isoformat(timespec="seconds")
    conteudo = baixar_com_tentativas(url)
    df = ler_csv_infodengue(conteudo)

    arquivo = Path(dir_raw) / f"{geocode}.csv"
    arquivo.write_bytes(conteudo)
    registrar_manifesto(Path(manifesto), data_hora, url, len(df), arquivo)
    return len(df)


def baixar_infodengue(municipios, dir_raw=DIR_RAW, manifesto=MANIFESTO, pausa=PAUSA):
    dir_raw = Path(dir_raw)
    dir_raw.mkdir(parents=True, exist_ok=True)
    falhas = []
    total = len(municipios)
    for i, (geocode, nome) in enumerate(municipios, start=1):
        if (dir_raw / f"{geocode}.csv").exists():
            print(f"[{i}/{total}] {nome} ({geocode}): já congelado, mantido")
            continue
        try:
            linhas = baixar_infodengue_municipio(geocode, dir_raw, manifesto)
            print(f"[{i}/{total}] {nome} ({geocode}): {linhas} semanas")
        except (RuntimeError, ValueError) as erro:
            print(f"[{i}/{total}] {nome} ({geocode}): FALHOU ({erro})")
            falhas.append((geocode, nome, str(erro)))
        time.sleep(pausa)
    return falhas


def main():
    try:
        municipios = carregar_municipios()
    except (RuntimeError, ValueError) as erro:
        sys.exit(f"ERRO: {erro}")
    print(f"{len(municipios)} municípios do ES (Serra = {GEOCODE_SERRA} presente)")

    falhas = baixar_infodengue(municipios)
    if falhas:
        lista = ", ".join(f"{nome} ({geocode})" for geocode, nome, _ in falhas)
        sys.exit(f"ERRO: {len(falhas)} município(s) não baixado(s): {lista}. Rode de novo para baixar só os que faltam.")
    print(f"dados de dengue dos {len(municipios)} municípios congelados em data/raw/")


if __name__ == "__main__":
    main()
# [/IA]
