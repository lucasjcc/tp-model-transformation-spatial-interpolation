# Sensibilidade ao truncamento e à convexificação

Execute na raiz do projeto de código, no MATLAB. A execução registrada usou R2026a Update 5. As rotinas preservam o estado do gerador aleatório e escrevem em `results/truncation/`, pasta ignorada pelo Git. Os resultados para arquivamento devem ser incluídos separadamente ao distribuir o repositório.

```matlab
addpath experiments
analyze_truncation;
analyze_hull_sensitivity;
analyze_mimo_truncation;
summarize_truncation;
export_truncation;
```

Para atualizar as peças do manuscrito, use `truncation.pdf` em `figures/` e `hull_rows.tex` em `tables/`. O exportador não modifica o artigo. Nenhuma dessas rotinas altera os parâmetros de `main.m` ou de Monte Carlo.

## Protocolo

- Cada observação no arquivo de execuções corresponde a um limiar sobre o mesmo tensor da partição. O zero identifica o controle B com interpolação multilinear dos valores preparados e pesos locais implícitos. Os demais valores são limiares relativos por modo (0,001, 0,005, 0,01, 0,025, 0,05, 0,10 e 0,20). A referência publicada permanece em 0,01. Nenhum parâmetro foi selecionado para reestimar os resultados principais.
- `runs.csv` e `summary.csv` contêm as quatro superfícies e os seis meses da NOAA. Em Random, há 50 partições sem reposição por superfície e proporção, com sementes 1–50, 51–100 e 101–150. Com 30% de treino, repete-se a preparação com ruído gaussiano em cinco níveis, incluindo zero. A mesma realização normal de semente 100000 + s é escalada por nível e pelo desvio padrão das respostas de treino. Grid usa uma partição determinística por proporção, sem ruído. O desvio padrão igual a zero nas linhas com n = 1 é uma convenção do MATLAB e não estima incerteza.
- `mimo_runs.csv` e `mimo_summary.csv` usam 50 partições aleatórias (sementes 1–50) com 313 nós de treino e 312 de teste. A referência conjunta de cada partição é a raiz da média dos erros quadráticos nas três saídas e em todos os nós de teste. O resumo calcula a média desses RMSEs.
- `hulls.csv` registra a comparação explícita em Franke e janeiro da NOAA (30% de treino nominal, Grid e sementes 51–60 de Random) e MIMO (duas partições originais, semente 1). Cada limiar positivo tem quatro representações. Local interpola os valores já truncados. CNO, SNNN e RNO-INO transformam o mesmo núcleo e os mesmos fatores. Quando dois limiares mantêm postos idênticos, as representações são reutilizadas após verificar a igualdade exata dos tensores reconstruídos.
- As avaliações completas usam a reconstrução multilinear e a contagem CNO pelo produto das dimensões afins acrescidas de um em cada modo. A transformação explícita é verificada no subconjunto acima, com tolerância absoluta de 1e-6 nos nós e no teste. Na presença do histórico `results/axis_cap/runs.csv`, a rotina bidimensional exige a reprodução das 1500 contagens e dos RMSEs com diferença inferior a 1e-10.

## Métricas

`storage_ratio` divide a quantidade de coeficientes da representação explícita pelo número de valores nodais de B. Os eixos comuns, estruturas internas e memória de trabalho são excluídos. `delta_B` e `delta_001` são as diferenças de RMSE em relação a B e ao limiar 0,01, respectivamente. `relative_loss` é a norma de Frobenius do resíduo do tensor dividida pela norma do tensor de entrada. `counts.csv` exige diferença inferior a −1e-10 para contar uma redução de erro e exclui os casos sem truncamento. A coluna `both` de `summary.csv` usa desigualdade estrita sem tolerância, portanto pode contar diferenças de arredondamento em Grid.

Em `hulls.csv`, `width_ratio` divide a amplitude dos consequentes pela amplitude nodal atingida. `median_abs_sum` é a mediana, nas consultas de teste, da soma das contribuições em módulo. Em aritmética exata ela é obtida avaliando o núcleo em módulo com pesos convexos. O produto por 1e-5 fornece a mediana do pior desvio absoluto para perturbações relativas dos consequentes com pesos fixos. `mean_peak` resume a média do maior peso por nó e direção. Não constitui uma medida de interpretabilidade semântica.

## Leitura dos resultados

A análise é descritiva. Os sorteios reutilizam os campos e as geometrias. As diferenças entre limiares no teste são úteis para estudar sensibilidade e não oferecem uma estimativa independente do desempenho de uma regra de seleção. Para escolher um limiar em outra aplicação, reserve dados de validação dentro do treinamento e estabeleça previamente o critério de custo e erro aceitável.

## Resultados verificados

Com 30% de treino e sem ruído adicional em Random, Franke passou de RMSE médio 0,03929 em B para 0,03791 no limiar 0,025 e 0,05470 em 0,10. Em janeiro da NOAA, 0,10 reduziu a média de 0,41864 para 0,41546 °C. O RMSE e a contagem de coeficientes caíram simultaneamente em 44 das 50 partições desse mês.

A tabela resume a função MIMO aleatória. O desvio padrão caracteriza a variação entre partições. O controle usa os 2.401 nós como regras locais implícitas. Coeficientes e RMSE conjunto são médias de 50 realizações.

| Relative cutoff | Joint RMSE | SD | Rules | Coefficients | Lower error and storage vs. B |
|---|---:|---:|---:|---:|---:|
| B | 0.11984 | 0.01121 | 2401.00 | 7203.00 | — |
| 0.001 | 0.11984 | 0.01121 | 2401.00 | 7399.00 | 0/50 |
| 0.005 | 0.11984 | 0.01121 | 2401.00 | 7399.00 | 0/50 |
| 0.01 | 0.11984 | 0.01121 | 2401.00 | 7399.00 | 0/50 |
| 0.025 | 0.11980 | 0.01121 | 2394.14 | 7378.28 | 1/50 |
| 0.05 | 0.11644 | 0.01179 | 1527.70 | 4758.38 | 50/50 |
| 0.1 | 0.08692 | 0.01265 | 197.36 | 696.94 | 50/50 |
| 0.2 | 0.09579 | 0.01426 | 64.98 | 274.74 | 48/50 |

O limiar 0,10 obteve a menor média conjunta entre os testados no MIMO Random. Em Grid, o RMSE conjunto foi 0,07717 do limiar 0,001 até 0,10 e aumentou para 0,08396 com 0,20. Os dois esquemas têm números de amostras e geometrias distintos.

A verificação explícita abrangeu 168 combinações de partição e limiar. Os três métodos geraram o mesmo número de regras em cada combinação. A maior diferença absoluta em relação ao tensor reconstruído ficou abaixo de 1,6 × 10⁻¹⁰ nos nós e nas consultas de teste. Em janeiro da NOAA com 0,01, as medianas de H em Random foram aproximadamente 138 mil (CNO), 325 (SNNN) e 49 (RNO-INO). No MIMO Random original com 0,10, a segunda saída apresentou H igual a 1,20 (CNO), 339,90 (SNNN) e 4,26 (RNO-INO). A comparação explícita do MIMO utiliza uma partição por esquema, mesmo com a extensão do ensaio de truncamento a 50 partições.

A figura e a tabela em inglês são geradas por `export_truncation`. As verificações cruzadas em `summarize_truncation` conferem 161 combinações da CNO com as varreduras, excluindo os sete casos MIMO Grid que só constam em `hulls.csv`.
