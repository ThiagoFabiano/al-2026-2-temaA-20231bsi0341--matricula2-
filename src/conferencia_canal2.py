# [IA] Claude Code - 2026-11-28 - extração do nível de alerta das páginas do InfoDengue (Canal 2) para as semanas sorteadas
import hashlib
import json
import re
import sys
import time
from datetime import datetime

import pandas as pd

from src import etapa1 as e1
from src.download import GEOCODE_SERRA, MANIFESTO, PAUSA, baixar_com_tentativas, registrar_manifesto

URL_PAGINA = "https://info.dengue.mat.br/alerta/{g}/dengue"
NIVEL_POR_SERIE = {"Alerta Verde": 1, "Alerta Amarelo": 2, "Alerta Laranja": 3, "Alerta Vermelho": 4}


def niveis_da_pagina(html):
    decodificador = json.JSONDecoder()
    niveis = {}
    for inicio in re.finditer(r'Plotly\.newPlot\(\s*"[^"]+",\s*', html):
        series, _ = decodificador.raw_decode(html, inicio.end())
        for serie in series:
            nivel = NIVEL_POR_SERIE.get(serie.get("name"))
            if nivel is None:
                continue
            for x in serie["x"]:
                data = x[:10]
                if data in niveis and niveis[data] != nivel:
                    raise ValueError(f"semana {data} aparece com dois níveis na página")
                niveis[data] = nivel
    if not niveis:
        raise ValueError("nenhuma série de alerta encontrada na página")
    return niveis


def conferir_municipio(nome, geocode, semanas):
    url = URL_PAGINA.format(g=geocode)
    extraido_em = datetime.now().astimezone().isoformat(timespec="seconds")
    conteudo = baixar_com_tentativas(url)
    niveis = niveis_da_pagina(conteudo.decode("utf-8"))
    return [
        {
            "municipio": nome,
            "SE": int(linha.SE),
            "inicio_semana": linha.inicio_semana,
            "nivel_site": niveis.get(linha.inicio_semana, pd.NA),
            "observacao": "" if linha.inicio_semana in niveis else "semana ausente na página",
            "extraido_em": extraido_em,
            "url": url,
            "sha256_pagina": hashlib.sha256(conteudo).hexdigest(),
        }
        for linha in semanas.itertuples()
    ]


def main(arquivo=e1.ARQ_CONFERENCIA_SITE):
    if arquivo.exists():
        sys.exit(f"ERRO: {arquivo.relative_to(e1.RAIZ)} já existe; a conferência é feita uma única vez")
    municipios = {"Serra": GEOCODE_SERRA}
    escolha = pd.read_csv(e1.ARQ_ESCOLHA)
    municipios[escolha["municipio"].item()] = int(escolha["geocode"].item())

    series = {nome: e1.carregar_serie(geocode) for nome, geocode in municipios.items()}
    sorteio = e1.sortear_conferencia(series)

    linhas = []
    for nome, geocode in municipios.items():
        try:
            linhas += conferir_municipio(nome, geocode, sorteio[sorteio["municipio"] == nome])
        except (RuntimeError, ValueError) as erro:
            sys.exit(f"ERRO em {nome}: {erro}")
        time.sleep(PAUSA)

    arquivo.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(linhas).to_csv(arquivo, index=False)
    urls = " ; ".join(URL_PAGINA.format(g=g) for g in municipios.values())
    registrar_manifesto(MANIFESTO, linhas[0]["extraido_em"], urls, len(linhas), arquivo)
    print(f"{len(linhas)} semanas extraídas das páginas do InfoDengue em {arquivo.relative_to(e1.RAIZ)}")


if __name__ == "__main__":
    main()
# [/IA]
