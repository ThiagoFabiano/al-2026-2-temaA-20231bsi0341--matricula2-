# Checklist da entrega — Trabalho A (dengue / cadeias de Markov)

Prazo: **8 de dezembro de 2026, 23h59**. A correção usa o commit apontado pela tag `entrega-final`; commits posteriores ao prazo são ignorados.

Legenda: `[x]` concluído · `[~]` parcial · `[ ]` a fazer. Atualize este arquivo no mesmo commit em que concluir cada item.

_Última atualização: 2026-12-04 (Etapas 7 e 8)._

## Cronograma restante

| Período | Meta | Responsável |
|---|---|---|
| até 3/12 | ~~Revisar e integrar E3 e E4 (PR); E5 e E6~~ feito | |
| até 5/12 | ~~E7 e E8~~ feito (falta baixar o Censo 2022) | |
| até 6/12 | Relatório: resultados, discussão, conclusão, apêndices | |
| 7/12 | Conferência final (Seção 12), clone limpo, tag `entrega-final` | |
| 8/12 | Envio do PDF `AL-2026-2-TemaA-20231BSI0341-20231BSI0325.pdf` | |

## 1. Dados (Seção 5)

- [x] Lista dos 78 municípios (IBGE) congelada em `data/raw/municipios_es.json`
- [x] CSV do InfoDengue dos 78 municípios, 2015–2025, em `data/raw/`, sem edição manual
- [x] `data/MANIFEST.txt` com data e hora, URL, linhas e SHA-256 de cada arquivo
- [x] Hash dos arquivos conferido contra o manifesto (`etapa1.conferir_manifesto`)
- [x] Canal 2: 10 semanas sorteadas (semente 2026) conferidas no site para Serra e Linhares
- [x] Canal 3: totais anuais da API comparados com os boletins da Sesa (2020 e 2021)
- [x] Critério para registros duplicados documentado (mantém o `versao_modelo` mais recente)
- [x] `run_all.py` trabalha só com a cópia congelada, sem internet

## 2. Etapas (Seção 8)

Cada etapa precisa de: código + tabelas/figuras em `results/` + verificação obrigatória + testes + seção no relatório.

| Etapa | Código | Verificação obrigatória | Testes | Relatório |
|---|---|---|---|---|
| E1 Auditoria dos dados | [x] | [x] soma por nível, lacunas, hashes, Canal 2 | [x] | [ ] |
| E2 Estimação de P̂ | [x] | [x] P̂ ≥ 0, P̂1 = 1, soma de C | [x] | [ ] |
| E3 Distribuição estacionária | [x] | [x] 3 métodos concordam até 1e-10; resíduo; Tabela 1 | [x] | [ ] |
| E4 Espectro e convergência | [x] | [x] soma = traço, produto = det (1e-10) | [x] | [ ] |
| E5 Permanência e primeira passagem | [x] | [x] Kac (erro ~1e-14); M pela matriz Z (diferença ~1e-13); m14 e m41 da Tabela 1 | [x] | [ ] |
| E6 Cadeia absorvente | [x] | [x] B1 = 1 (erro ≤ 2e-16); t, Var e B da Tabela 1; Neumann | [x] | [ ] |
| E7 Previsão fora da amostra | [x] | [x] previsões somam 1 (desvio < 1e-12); nenhuma semana de 2023–2025 no treino | [x] | [ ] |
| E8 Homogeneidade, ordem, municípios | [~] | [x] linhas de 16 estados estocásticas e com estrutura (i,j)→(j,k); G² igual nas 2 implementações (dif. ~3e-12) | [x] | [ ] |

### Detalhe das etapas

**E5** — [x] permanência 1/(1 − p̂ii) × corridas observadas (sem as censuradas pelo início, pelo fim ou por lacunas) · [x] histograma das durações no nível 4 × geométrica · [x] M pelos 4 sistemas 3×3 e pela matriz Z · [x] tempos empíricos de primeira passagem 1→4 e 4→1 × m14 e m41

**E6** — [x] nível 4 absorvente: N, t e desvio-padrão · [x] transientes {2,3}, absorventes {1,4}: B = NR · [x] episódios empíricos (entrada em 2 vindo de 1 até a primeira visita a 1 ou 4), proporção terminada em 4, IC binomial de 95% (Wilson) e número de episódios · [x] N pela inversa × somas parciais de Neumann para K crescente (1 a 100 pedidos, mais 200, 500 e 1000 porque ρ(Q) ≈ 0,96–0,99)

**E7** — [x] P̂ de treino com 2015–2022, teste em 2023–2025 · [x] Brier multicategoria e log-score (piso 1e-6) para h ∈ {1, 4, 8} · [x] referências: persistência e climatologia · [x] tabela horizonte × método (Serra e Linhares) · [x] gráfico de 2024: probabilidade prevista do nível 4 com h = 4 × nível observado

**E8** — [x] P̂A (SE 1–26) e P̂B (SE 27–53) do ES; G² e graus de liberdade; quantil 0,95 da qui-quadrado · [x] G² conferido com `scipy.stats` · [x] A = P̂A²⁶P̂B²⁶ e sua π · [x] cadeia de 2ª ordem de Serra em 16 estados; BIC das ordens 1 e 2 (com as duas contagens de parâmetros); marginal da π de 16 estados · [x] π4, \|λ2\| e m14 de todos os elegíveis; tabela dos 10 maiores π4 · [~] gráfico π4 × população: **falta rodar uma vez `python -m src.download_censo`** (hoje usa o `pop` do InfoDengue) e commitar `data/raw/censo2022_es.json` + `MANIFEST.txt` · [ ] justificar por escrito os graus de liberdade e a contagem de parâmetros do BIC

## 3. Ferramentas e verificação (Seção 7)

- [x] Método das potências e iteração π(k+1) = π(k)P escritos em laço explícito (`markov.pi_potencias`)
- [x] Quadrados sucessivos escritos explicitamente (`markov.potencia_quadrados`)
- [x] Aleatoriedade com `numpy.random.default_rng(2026)`
- [~] Cada grandeza central por 2 caminhos: π [x], espectro [x], P̂ⁿ [x], M [x] (E5), N [x] (E6), t e B [x] (E6, t confere com m14 da E5)
- [ ] Relatório explica cada função de biblioteca usada (`linalg.solve` = LU com pivotamento parcial; `linalg.eig` = QR sobre a forma de Hessenberg; `linalg.inv`; `scipy.stats.chi2`)

## 4. Repositório (Entregável 1 — 8,0 pontos)

- [ ] **Repositório público** (sem isso, R1–R4 valem zero)
- [ ]**Nome do repositório** com as duas matrículas: renomear `al-2026-2-temaA-20231bsi0341--matricula2-` para `al-2026-2-temaA-20231bsi0341-20231bsi0325`  e atualizar o `git remote set-url`
- [x] `README.md` com integrantes, município escolhido, Python, comandos, tabela figura/tabela → arquivo
- [x] `README.md`: tempo final de execução e linhas das Etapas 5–8 na tabela
- [x] `requirements.txt` com versões fixadas
- [x] `IA_REGISTRO.md` atualizado a cada uso
- [x] Trechos de código feitos com IA entre `# [IA]` e `# [/IA]`
- [x] `python run_all.py` gera todas as tabelas e figuras do relatório em menos de 30 min (hoje: ~11 s para E1–E8)
- [x] `pytest` cobrindo: Tabela 1 [x] · concordância entre métodos [x] · P̂1 = 1 [x] · Kac [x] · B1 = 1 [x] · série com lacuna feita à mão [x] · corridas e episódios em séries feitas à mão (E5, E6) [x] · E7 e E8 [x] — 117 testes passando
- [x] **Histórico de commits** (situação em 3/12, contando merges):
  - [x] ≥ 15 commits no total — hoje 17 (14 sem contar merges)
  - [x] ≥ 6 dias distintos — hoje 6 (19/11, 21/11, 28/11, 1/12, 2/12, 3/12)
  - [x] ≥ 5 commits de cada integrante — Gabriel: 7 (6 sem merge) · Thiago: 10 (8 sem merge)
  - Commits com e-mails diferentes do mesmo integrante: conferir se todos estão vinculados à conta do GitHub
- [ ] **Tag `entrega-final`** no commit final: `git tag entrega-final && git push origin entrega-final`

## 5. Relatório (Entregável 2 — 12,0 pontos)

- [ ] Template `ifes8` (abnTEX2, Overleaf); ABNT NBR 6023 e 10520
- [ ] Pré-textuais: capa, folha de rosto com os dois integrantes, resumo e abstract com palavras-chave, listas de figuras e tabelas, sumário
- [ ] 1 Introdução (1,5–2 p.): contexto, problema, pergunta, objetivos, **link do repositório e tag**
- [ ] 2 Fundamentação (4–5 p.): definições, métodos numéricos e as 5 proposições demonstradas:
  - [ ] P1. Produto de estocásticas é estocástico; logo Pⁿ é estocástica
  - [ ] P2. 1 é autovalor e |λ| ≤ 1 (via ‖P‖∞ = 1)
  - [ ] P3. π(0)Pᵗ − π = Σₖ≥₂ cₖλₖᵗvₖᵀ
  - [ ] P4. ‖Qᵐ‖∞ < 1 ⇒ I − Q invertível e (I − Q)⁻¹ = Σ Qᵏ
  - [ ] P5. Equação de primeira passagem (2) pelo primeiro passo
- [ ] 3 Dados e método (2–3 p.): canais, conferência, congelamento, tratamento, municípios, ferramentas, ambiente
- [ ] 4 Resultados (6–8 p.): uma seção por etapa com objetivo, procedimento, resultado, verificação e interpretação
- [ ] 5 Discussão (1,5–2 p.), com pelo menos um número próprio em cada ponto:
  - [ ] Modelo de um modelo · [ ] Decisão sob incerteza · [ ] Dados públicos e reprodutibilidade · [ ] Desigualdade e limites
- [ ] 6 Conclusão (0,5–1 p.)
- [ ] Pelo menos 5 fontes substantivas, com o gênero identificado: institucional · científica sobre InfoDengue/dengue · vacina · Álgebra Linear/Markov · jornalística datada
- [ ] Todas as fontes consultadas no original
- [ ] Figuras e tabelas numeradas, com título e fonte, citadas antes de aparecer, legíveis em P&B; matrizes com até 6 casas
- [ ] **15 a 20 páginas textuais** (da Introdução à Conclusão)
- [ ] Apêndice A: tabela de uso de IA + termo de responsabilidade assinado pelos dois
- [ ] Apêndice B: tabela comando → artefato gerado
- [ ] Apêndice C: contribuição de cada integrante

## 6. Conferência final (Seção 12)

- [ ] Repositório público; tag `entrega-final` aponta para o commit certo
- [ ] Clone limpo: `pip install -r requirements.txt`, `pytest` e `python run_all.py` sem erro e **sem internet**
- [ ] Hashes conferem com o manifesto; Canais 2 e 3 registrados
- [ ] Somas de transições, linhas estocásticas, métodos concordantes, Kac e B1 = 1 conferidos
- [ ] Cada número do relatório confere com um arquivo em `results/`
- [ ] Apêndices A, B e C presentes; `IA_REGISTRO.md` completo
- [ ] PDF enviado com o nome `AL-2026-2-TemaA-20231BSI0341-20231BSI0325.pdf`
- [ ] Os dois integrantes conseguem explicar qualquer trecho do código e das demonstrações (arguição)
