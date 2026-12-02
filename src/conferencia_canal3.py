# [IA] Claude Code - 2026-11-28 - download dos boletins de fechamento da Sesa-ES usados na conferência do Canal 3
import sys
import time
from datetime import datetime

from src.download import DIR_RAW, MANIFESTO, PAUSA, baixar_com_tentativas, registrar_manifesto

DIR_CANAL3 = DIR_RAW.parent / "canal3"
BOLETINS = {
    "boletim_saude_ambiental_2020_dez.pdf":
        "https://saude.es.gov.br/media/Vigil%C3%A2ncia%20Ambiental/Boletim%20Saude%20Ambiental%20dezembro.pdf",
    "boletim_saude_ambiental_2021_dez.pdf":
        "https://saude.es.gov.br/media/Vigil%C3%A2ncia%20Ambiental/Boletim%20Sa%C3%BAde%20Ambiental%20dezembro.pdf",
}


def baixar_boletins(dir_canal3=DIR_CANAL3, manifesto=MANIFESTO):
    dir_canal3.mkdir(parents=True, exist_ok=True)
    for nome, url in BOLETINS.items():
        arquivo = dir_canal3 / nome
        if arquivo.exists():
            print(f"{nome}: já congelado, mantido")
            continue
        data_hora = datetime.now().astimezone().isoformat(timespec="seconds")
        conteudo = baixar_com_tentativas(url)
        if not conteudo.startswith(b"%PDF"):
            raise ValueError(f"{url} não devolveu um PDF")
        arquivo.write_bytes(conteudo)
        registrar_manifesto(manifesto, data_hora, url, 1, arquivo)
        print(f"{nome}: {len(conteudo)} bytes")
        time.sleep(PAUSA)


def main():
    try:
        baixar_boletins()
    except (RuntimeError, ValueError) as erro:
        sys.exit(f"ERRO: {erro}")


if __name__ == "__main__":
    main()
# [/IA]
