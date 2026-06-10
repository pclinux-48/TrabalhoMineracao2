# Trabalho 2 - Agrupamento

Este projeto avalia algoritmos de agrupamento nas bases `2dnormals.csv` e `3-spiral.csv`, utilizando apenas as coordenadas `x` e `y` como entrada dos modelos. A coluna `grupo` nao e usada no treinamento dos algoritmos, sendo reservada apenas para a avaliacao final dos resultados.

## Algoritmos avaliados

- `KMeans`
- `AgglomerativeClustering`
- `DBSCAN`

## Bases analisadas

- `2dnormals.csv`: base bidimensional com 1000 instancias e 2 grupos reais.
- `3-spiral.csv`: base bidimensional com 312 instancias e 3 grupos reais.

## Metodologia

- Uso apenas dos atributos `x` e `y` como entrada.
- Padronizacao dos dados com `StandardScaler`.
- Teste de diferentes hiperparametros para cada algoritmo.
- Analise quantitativa por meio das metricas `ARI` e `NMI`.
- Analise visual com graficos dos agrupamentos gerados.

## O que sao ARI e NMI?

As metricas `ARI` e `NMI` sao usadas para comparar o agrupamento encontrado pelo algoritmo com os grupos reais da base. Elas servem apenas para avaliacao dos resultados, e nao como entrada do processo de agrupamento.

### ARI

`ARI` significa `Adjusted Rand Index`.

- Mede o grau de semelhanca entre o agrupamento previsto e os grupos reais.
- Considera pares de instancias e verifica se eles foram colocados juntos ou separados de forma consistente.
- E ajustado para descontar concordancias que aconteceriam apenas por acaso.

Interpretacao do `ARI`:

- `1.0`: agrupamento perfeito.
- `0.0`: desempenho equivalente ao acaso.
- Valor negativo: pior que o acaso.

### NMI

`NMI` significa `Normalized Mutual Information`.

- Mede quanta informacao o agrupamento encontrado compartilha com os grupos reais.
- Indica o quanto conhecer o cluster previsto ajuda a identificar o grupo verdadeiro.
- Seu valor e normalizado para variar entre `0` e `1`.

Interpretacao do `NMI`:

- `1.0`: correspondencia perfeita entre clusters e grupos reais.
- `0.0`: ausencia de relacao entre o agrupamento e os grupos reais.
- Quanto maior o valor, melhor o desempenho do algoritmo.

### Por que usar as duas metricas?

- O `ARI` enfatiza a concordancia entre pares de instancias.
- O `NMI` enfatiza a quantidade de informacao compartilhada entre as particoes.
- Juntas, essas metricas oferecem uma avaliacao mais completa da qualidade dos agrupamentos.

## Principais resultados

- Na base `2dnormals`, o melhor desempenho foi obtido pelo `KMeans`.
- Na base `3-spiral`, os melhores desempenhos foram obtidos por `DBSCAN` e `AgglomerativeClustering` com `single linkage`.

## Arquivos gerados

- Relatorio completo: `RELATORIO_AGRUPAMENTO.md`
- Resultados detalhados: `outputs/all_experiment_results.csv`
- Melhores resultados por algoritmo: `outputs/best_by_algorithm.csv`
- Tabela resumida: `outputs/tabela_melhores_resultados.csv`

## Aplicacao Markdown para PDF

O projeto tambem inclui uma aplicacao local para converter arquivos Markdown em PDF.

Arquivos principais:

- `md_to_pdf_app.py`: interface web local em Streamlit.
- `markdown_pdf.py`: logica de conversao de Markdown para PDF.

Funcionalidades:

- upload de arquivo `.md`;
- selecao de arquivos Markdown ja existentes no projeto;
- pre-visualizacao do conteudo;
- geracao e download do PDF;
- salvamento automatico em `outputs/pdf_exports/`.

Para iniciar a aplicacao:

```bash
.venv/bin/python -m streamlit run md_to_pdf_app.py
```

## Execucao

Para reproduzir os experimentos:

```bash
.venv/bin/python run_clustering_analysis.py
```
