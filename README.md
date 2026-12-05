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

Tempo aproximado de execução de `run_all.py`: cerca de 11 s para as oito etapas.

`src/download.py` foi executado uma única vez para gerar `data/raw/` e `data/MANIFEST.txt` e **não** faz parte de `run_all.py`.

Registros duplicados (mesmo município e mesma SE) são detectados na Etapa 1; o critério é manter o registro de `versao_modelo` mais recente, que é a estimativa mais atual do InfoDengue. No download congelado não há duplicatas.

Em 2021 a API do InfoDengue praticamente não tem notificações de dengue no ES (144 casos no estado, contra 15.364 no boletim da Sesa, e 46 semanas com zero casos no estado inteiro); os níveis de 2021 ficam todos em 1 por falha de alimentação da fonte, e não por ausência de dengue. Os dados não foram alterados: o ano é sinalizado em `results/tabelas/e1_notificacao_anual_es.csv` e na conferência do Canal 3.

`src/conferencia_canal2.py` também foi executado uma única vez: extraiu das páginas do InfoDengue o nível das 10 semanas sorteadas de Serra e de Linhares (Canal 2) para `data/conferencia_canal2_site.csv` (registrado no manifesto). Não faz parte de `run_all.py`.

`src/download_censo.py` é executado uma única vez (`python -m src.download_censo`): baixa a população residente do Censo 2022 dos 78 municípios (IBGE, tabela 4709) para `data/raw/censo2022_es.json` e registra no manifesto. A Etapa 8 usa esse arquivo no gráfico de π₄ × população; enquanto ele não existir, usa o campo `pop` do InfoDengue e avisa no terminal e em `e8_verificacao.csv`. Não faz parte de `run_all.py`.

`src/conferencia_canal3.py` foi executado uma única vez: baixou os Boletins Saúde Ambiental da Sesa-ES de dezembro de 2020 e de 2021 para `data/canal3/` (registrados no manifesto). Os totais de casos transcritos deles estão em `data/conferencia_canal3_sesa.csv`, com página e tabela de origem.

## Organização

```
data/raw/            CSV brutos congelados do InfoDengue
data/MANIFEST.txt    data/hora, URL, linhas e SHA-256 de cada arquivo
src/download.py      download (executado uma única vez)
src/conferencia_canal2.py  extração do Canal 2 (executada uma única vez)
src/conferencia_canal3.py  boletins da Sesa do Canal 3 (executado uma única vez)
src/download_censo.py      população do Censo 2022 (executado uma única vez)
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
| Permanência teórica × corridas observadas (E5) | `results/tabelas/e5_permanencia.csv` | `src/etapa5.py` |
| Durações no nível 4 × geométrica (E5) | `results/figuras/e5_duracao_nivel4.png` | `src/etapa5.py` |
| Matriz M de primeira passagem (E5) | `results/tabelas/e5_M_{serra,escolhido,es}.csv` | `src/etapa5.py` |
| Kac e M por sistemas × M por Z (E5) | `results/tabelas/e5_verificacao.csv` | `src/etapa5.py` |
| m14 e m41 × tempos empíricos (E5) | `results/tabelas/e5_primeira_passagem.csv` | `src/etapa5.py` |
| Tempo até o primeiro vermelho, t e desvio-padrão (E6) | `results/tabelas/e6_tempo_ate_vermelho.csv` | `src/etapa6.py` |
| Matriz fundamental N (E6) | `results/tabelas/e6_N_{serra,escolhido,es}.csv` | `src/etapa6.py` |
| B = NR, vermelho antes do verde (E6) | `results/tabelas/e6_B.csv` | `src/etapa6.py` |
| Episódios empíricos com IC de Wilson (E6) | `results/tabelas/e6_episodios.csv` | `src/etapa6.py` |
| N pela inversa × somas parciais de Neumann (E6) | `results/tabelas/e6_neumann.csv`, `results/figuras/e6_neumann.png` | `src/etapa6.py` |
| Verificações da E6 (B1 = 1) | `results/tabelas/e6_verificacao.csv` | `src/etapa6.py` |
| Brier e log-score por horizonte × método (E7) | `results/tabelas/e7_pontuacoes.csv` | `src/etapa7.py` |
| P̂ de treino: transições, π, \|λ2\| e meia-vida (E7) | `results/tabelas/e7_treino.csv` | `src/etapa7.py` |
| Previsão do nível 4 em 2024, h = 4 (E7) | `results/tabelas/e7_previsoes_2024_h4.csv`, `results/figuras/e7_previsao_2024_h4.png` | `src/etapa7.py` |
| Verificações da E7 (somas, vazamento) | `results/tabelas/e7_verificacao.csv` | `src/etapa7.py` |
| G², gl, quantil e p-valor da sazonalidade (E8a) | `results/tabelas/e8_sazonalidade.csv` | `src/etapa8.py` |
| P̂A, P̂B e matriz anual A (E8a) | `results/tabelas/e8_P_{A,B,anual}_es.csv` | `src/etapa8.py` |
| π de P̂, P̂A, P̂B e A (E8a) | `results/tabelas/e8_pi_sazonal.csv` | `src/etapa8.py` |
| Log-verossimilhança e BIC das ordens 1 e 2 (E8b) | `results/tabelas/e8_ordem_bic.csv` | `src/etapa8.py` |
| Matriz de 16 estados de Serra (E8b) | `results/tabelas/e8_P16_serra.csv` | `src/etapa8.py` |
| Marginal da π de 16 estados × π de 1ª ordem (E8b) | `results/tabelas/e8_pi_ordem2.csv` | `src/etapa8.py` |
| π4, \|λ2\| e m14 dos municípios elegíveis (E8c) | `results/tabelas/e8_municipios.csv` | `src/etapa8.py` |
| Dez maiores π4 (E8c) | `results/tabelas/e8_top10_pi4.csv` | `src/etapa8.py` |
| π4 × população (E8c) | `results/figuras/e8_pi4_populacao.png` | `src/etapa8.py` |
| Verificações da E8 | `results/tabelas/e8_verificacao.csv` | `src/etapa8.py` |
