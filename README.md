# Álgebra Linear 2026/2 — Trabalho Prático, Tema A

**Vigilância em estados: cadeias de Markov e a dinâmica dos alertas de dengue no Espírito Santo**

IFES Campus Serra — Bacharelado em Sistemas de Informação — Prof. Fidelis Zanetti de Castro

## Integrantes

| Nome | Matrícula |
|---|---|
| Thiago Fabiano | 20231BSI0341 |
| Gabriel Oliveira | 20231BSI0325 |

## Objetivo

Modelar a sequência semanal dos níveis de alerta do InfoDengue (1 verde, 2 amarelo, 3 laranja, 4 vermelho) como cadeia de Markov e usar a matriz de transição para responder perguntas sobre a dinâmica dos alertas em Serra, em um segundo município e no ES agregado.

**Município escolhido:** Linhares (3203205) _(justificativa no relatório)_

## Ambiente

- Python 3.12.7 (mínimo exigido: 3.10)
- Dependências com versões fixadas em `requirements.txt`

## Como instalar, executar e testar

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py   # regenera results/ a partir de data/raw/, sem internet
pytest
```

Tempo aproximado de execução de `run_all.py`: cerca de 6 s para as Etapas 1 a 4. As Etapas 5 a 8 ainda não estão implementadas: `run_all.py` as lista como pendentes ao final, sem interromper a execução.

`src/download.py` foi executado uma única vez para gerar `data/raw/` e `data/MANIFEST.txt` e **não** faz parte de `run_all.py`.

Registros duplicados (mesmo município e mesma SE) são detectados na Etapa 1; o critério é manter o registro de `versao_modelo` mais recente, que é a estimativa mais atual do InfoDengue. No download congelado não há duplicatas.

Em 2021 a API do InfoDengue praticamente não tem notificações de dengue no ES (144 casos no estado, contra 15.364 no boletim da Sesa, e 46 semanas com zero casos no estado inteiro); os níveis de 2021 ficam todos em 1 por falha de alimentação da fonte, e não por ausência de dengue. Os dados não foram alterados: o ano é sinalizado em `results/tabelas/e1_notificacao_anual_es.csv` e na conferência do Canal 3.

`src/conferencia_canal2.py` também foi executado uma única vez: extraiu das páginas do InfoDengue o nível das 10 semanas sorteadas de Serra e de Linhares (Canal 2) para `data/conferencia_canal2_site.csv` (registrado no manifesto). Não faz parte de `run_all.py`.

`src/conferencia_canal3.py` foi executado uma única vez: baixou os Boletins Saúde Ambiental da Sesa-ES de dezembro de 2020 e de 2021 para `data/canal3/` (registrados no manifesto). Os totais de casos transcritos deles estão em `data/conferencia_canal3_sesa.csv`, com página e tabela de origem.

## Organização

```
data/raw/            CSV brutos congelados do InfoDengue
data/MANIFEST.txt    data/hora, URL, linhas e SHA-256 de cada arquivo
src/download.py      download (executado uma única vez)
src/conferencia_canal2.py  extração do Canal 2 (executada uma única vez)
src/conferencia_canal3.py  boletins da Sesa do Canal 3 (executado uma única vez)
src/markov.py        funções gerais de cadeias de Markov
src/etapa1.py ... src/etapa8.py
tests/               testes automatizados (pytest)
results/tabelas/     tabelas (CSV) usadas no relatório
results/figuras/     figuras usadas no relatório
relatorio/           fonte do relatório e PDF
checklist.md         situação de cada item da entrega
```

## Figuras e tabelas do relatório

| Item do relatório | Arquivo | Gerado por |
|---|---|---|
| Auditoria dos 78 municípios (E1) | `results/e1_auditoria.csv` | `src/etapa1.py` |
| Municípios elegíveis e escolha (E1) | `results/tabelas/e1_elegiveis.csv`, `results/tabelas/e1_municipio_escolhido.csv` | `src/etapa1.py` |
| Conferência do Canal 2, 10 semanas sorteadas (E1) | `results/tabelas/e1_conferencia_canal2.csv` | `src/etapa1.py` |
| Casos anuais de Serra (E1) | `results/tabelas/e1_casos_anuais_serra.csv` | `src/etapa1.py` |
| Conferência do Canal 3, API × boletins da Sesa 2020 e 2021 (E1) | `results/tabelas/e1_conferencia_canal3.csv` | `src/etapa1.py` |
| Casos anuais da API no ES e semanas sem nenhum caso no estado (E1) | `results/tabelas/e1_notificacao_anual_es.csv` | `src/etapa1.py` |
| Série de níveis de Serra (E1) | `results/figuras/e1_serie_serra.png` | `src/etapa1.py` |
| Mapa de calor município × ano, nível ≥ 3 (E1) | `results/figuras/e1_mapa_nivel3_ano.png`, `results/tabelas/e1_fracao_nivel3_ano.csv` | `src/etapa1.py` |
| C, P̂, erros-padrão e P̂ com Laplace (E2) | `results/tabelas/e2_{C,P,erro_padrao,P_laplace}_{serra,escolhido,es}.csv` | `src/etapa2.py` |
| π e ‖π − π^(α)‖₁ (E2) | `results/tabelas/e2_pi_laplace.csv` | `src/etapa2.py` |
| Verificações da E2 | `results/tabelas/e2_verificacao.csv` | `src/etapa2.py` |
| Mapas de calor de P̂ (E2) | `results/figuras/e2_mapas_P.png` | `src/etapa2.py` |
| π por três métodos e iterações do método das potências (E3) | `results/tabelas/e3_pi_metodos.csv` | `src/etapa3.py` |
| Concordância entre métodos, resíduo e iterações × \|λ2\| (E3) | `results/tabelas/e3_concordancia.csv` | `src/etapa3.py` |
| Menor k com P̂ᵏ > 0 e limite de Wielandt (E3) | `results/tabelas/e3_primitividade.csv` | `src/etapa3.py` |
| π × frequência empírica de ocupação (E3) | `results/tabelas/e3_pi_vs_empirica.csv`, `results/figuras/e3_pi_vs_empirica.png` | `src/etapa3.py` |
| Autovalores (E4) | `results/tabelas/e4_espectro.csv` | `src/etapa4.py` |
| \|λ2\|, meia-vida, traço/determinante, κ1(V) e diferenças entre os cálculos de P̂⁵² (E4) | `results/tabelas/e4_resumo.csv` | `src/etapa4.py` |
| P̂⁵² (E4) | `results/tabelas/e4_P52_{serra,escolhido,es}.csv` | `src/etapa4.py` |
| Convergência ‖eᵢP̂ⁿ − π‖₁ com a reta C\|λ2\|ⁿ (E4) | `results/tabelas/e4_distancias.csv`, `results/figuras/e4_convergencia.png` | `src/etapa4.py` |
