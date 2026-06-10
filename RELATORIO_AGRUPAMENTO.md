# Relatorio de Agrupamento

## Objetivo

Avaliar os algoritmos `KMeans`, `AgglomerativeClustering` e `DBSCAN` nas bases `2dnormals.csv` e `3-spiral.csv`, usando apenas as coordenadas `x` e `y` como entrada. A coluna `grupo` foi utilizada somente para avaliacao final, nunca como entrada dos algoritmos.

## Metodologia

- Padronizacao das variaveis `x` e `y` com `StandardScaler`.
- Varredura de hiperparametros para cada algoritmo:
  - `KMeans`: `n_clusters` de 2 a 6 e `init` em `k-means++` e `random`.
  - `AgglomerativeClustering`: `n_clusters` de 2 a 6 e `linkage` em `ward`, `complete`, `average` e `single`.
  - `DBSCAN`: varios valores de `eps` e `min_samples`.
- Avaliacao externa com `Adjusted Rand Index (ARI)` e `Normalized Mutual Information (NMI)`.
- Avaliacao interna com `silhouette`, apenas como apoio interpretativo.
- Geracao de graficos com os grupos reais e com o melhor resultado de cada algoritmo.

## Resumo dos dados

- `2dnormals.csv`: 1000 instancias, 2 grupos reais.
- `3-spiral.csv`: 312 instancias, 3 grupos reais.

## Melhores resultados por base

### Base `2dnormals`

| Algoritmo | Melhor configuracao | ARI | NMI | Observacao |
| --- | --- | ---: | ---: | --- |
| KMeans | `n_clusters=2`, `init='k-means++'` | 0.705 | 0.601 | Melhor separacao global entre os tres algoritmos |
| AgglomerativeClustering | `n_clusters=2`, `linkage='ward'` | 0.614 | 0.511 | Resultado bom, mas inferior ao K-Means |
| DBSCAN | `eps=0.12`, `min_samples=5` | 0.081 | 0.174 | Fragmentou os dados em muitos grupos e ruido |

**Conclusao para `2dnormals`:**

O melhor algoritmo foi o `KMeans`. Isso faz sentido porque a base possui dois grupos com formato aproximadamente gaussiano e relativamente compacto. O `AgglomerativeClustering` com `ward` tambem funcionou razoavelmente bem, pois tende a formar grupos mais esfericos. Ja o `DBSCAN` foi inadequado para essa base dentro da grade testada, produzindo muitos microgrupos e muitos pontos marcados como ruido, o que prejudicou bastante o ARI e o NMI.

### Base `3-spiral`

| Algoritmo | Melhor configuracao | ARI | NMI | Observacao |
| --- | --- | ---: | ---: | --- |
| DBSCAN | `eps=0.18`, `min_samples=3` | 1.000 | 1.000 | Recuperou perfeitamente as tres espirais |
| AgglomerativeClustering | `n_clusters=3`, `linkage='single'` | 1.000 | 1.000 | Tambem recuperou perfeitamente as tres espirais |
| KMeans | `n_clusters=6`, `init='k-means++'` | 0.006 | 0.019 | Nao capturou a geometria nao convexa |

**Conclusao para `3-spiral`:**

Os melhores algoritmos foram `DBSCAN` e `AgglomerativeClustering` com `single linkage`, ambos com desempenho perfeito nas metricas externas. Isso acontece porque as espirais possuem formato nao convexo, algo que o `KMeans` nao consegue modelar bem, pois tende a formar grupos aproximadamente circulares ou convexos. O `single linkage` consegue seguir a conectividade da estrutura em espiral, e o `DBSCAN` tambem se adapta muito bem a grupos definidos por densidade e formato arbitrario.

## Justificativa final

- Para `2dnormals`, o `KMeans` apresentou o melhor desempenho porque os grupos reais sao compactos e proximos do tipo de estrutura que esse algoritmo assume.
- Para `3-spiral`, `DBSCAN` e `AgglomerativeClustering` com `single linkage` foram superiores porque conseguem representar grupos com formato complexo e nao convexo.
- O valor de `silhouette` na base `3-spiral` nao foi alto mesmo nos melhores casos, o que nao invalida o resultado. Essa metrica favorece grupos compactos e convexos, entao ela nao reflete tao bem estruturas em espiral. Nesse cenario, `ARI`, `NMI` e a inspecao visual sao indicadores mais adequados.

## Analise dos hiperparametros

Para evidenciar que os experimentos foram realmente realizados com variacao de hiperparametros, foram gerados arquivos especificos com os melhores cenarios testados e heatmaps de `ARI` para cada algoritmo.

### Como interpretar os heatmaps

- Nos heatmaps, cada celula representa uma combinacao de hiperparametros.
- Quanto maior o valor de `ARI`, melhor foi a correspondencia entre os clusters obtidos e os grupos reais.
- Isso permite visualizar rapidamente quais regioes do espaco de hiperparametros funcionaram melhor ou pior.

### Evidencias principais

- Em `2dnormals`, o `KMeans` teve melhor desempenho quando `n_clusters=2`, o que confirma que a base e naturalmente bem descrita por dois grupos compactos.
- Em `2dnormals`, o `AgglomerativeClustering` tambem funcionou melhor com `n_clusters=2`, principalmente com `linkage='ward'`.
- Em `2dnormals`, o `DBSCAN` foi muito sensivel aos hiperparametros, produzindo muitos clusters e muito ruido na maior parte das combinacoes testadas.
- Em `3-spiral`, o `AgglomerativeClustering` com `single linkage` melhorou drasticamente quando `n_clusters=3`, mostrando aderencia ao formato em espiral.
- Em `3-spiral`, o `DBSCAN` apresentou varias combinacoes com desempenho perfeito, especialmente com `min_samples=3` e valores intermediarios de `eps`.
- Em `3-spiral`, o `KMeans` permaneceu fraco em praticamente todas as configuracoes, o que reforca sua limitacao para grupos nao convexos.

### Arquivos de apoio

- Tabelas com os 5 melhores cenarios por algoritmo e base: `outputs/hyperparameter_summary.md`
- Comentarios resumidos sobre melhor, pior e media de `ARI`: `outputs/hyperparameter_commentary.md`
- Resultados completos com os hiperparametros separados em colunas: `outputs/all_experiment_results_enriched.csv`
- Heatmap do `KMeans` em `2dnormals`: `outputs/2dnormals_kmeans_ari_heatmap.png`
- Heatmap do `AgglomerativeClustering` em `2dnormals`: `outputs/2dnormals_agglomerative_ari_heatmap.png`
- Heatmap do `DBSCAN` em `2dnormals`: `outputs/2dnormals_dbscan_ari_heatmap.png`
- Heatmap do `KMeans` em `3-spiral`: `outputs/3-spiral_kmeans_ari_heatmap.png`
- Heatmap do `AgglomerativeClustering` em `3-spiral`: `outputs/3-spiral_agglomerative_ari_heatmap.png`
- Heatmap do `DBSCAN` em `3-spiral`: `outputs/3-spiral_dbscan_ari_heatmap.png`

### Resumo interpretativo

Essa apresentacao dos hiperparametros deixa mais claro que nao foi feita apenas uma execucao por algoritmo. Em vez disso, houve uma exploracao sistematica de varias configuracoes, permitindo justificar de forma objetiva por que determinados algoritmos foram melhores em cada base.

## Arquivos gerados

- Resultados completos: `outputs/all_experiment_results.csv`
- Melhores resultados por algoritmo: `outputs/best_by_algorithm.csv`
- Resultados completos enriquecidos com hiperparametros em colunas: `outputs/all_experiment_results_enriched.csv`
- Tabelas top 5 por algoritmo e base: `outputs/*_top5_hyperparams.csv`
- Resumo em Markdown dos hiperparametros: `outputs/hyperparameter_summary.md`
- Comentarios resumidos dos hiperparametros: `outputs/hyperparameter_commentary.md`
- Graficos da base `2dnormals`: arquivos `outputs/2dnormals_*.png`
- Graficos da base `3-spiral`: arquivos `outputs/3-spiral_*.png`

## Reproducao

Para executar novamente:

```bash
.venv/bin/python run_clustering_analysis.py
```
