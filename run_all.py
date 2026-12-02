import importlib

ETAPAS = [f"src.etapa{i}" for i in range(1, 9)]


def main():
    # [IA] Claude Code - 2026-11-28 - etapas ainda não implementadas são listadas como pendentes em vez de interromper a execução
    pendentes = []
    for nome in ETAPAS:
        print(f"== {nome}")
        try:
            importlib.import_module(nome).main()
        except NotImplementedError as aviso:
            print(f"pendente: {aviso}")
            pendentes.append(nome)
    if pendentes:
        print(f"etapas pendentes: {', '.join(pendentes)}")
    # [/IA]


if __name__ == "__main__":
    main()
