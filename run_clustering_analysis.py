from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")


@dataclass
class ExperimentResult:
    # Estrutura unica para guardar o resultado de cada configuracao testada.
    dataset: str
    algorithm: str
    params: str
    ari: float
    nmi: float
    silhouette: float | None
    n_clusters_found: int
    noise_points: int


def load_dataset(csv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    # A coluna "grupo" fica separada para avaliacao; os algoritmos recebem apenas x e y.
    df = pd.read_csv(csv_path)
    features = df[["x", "y"]].copy()
    labels = df["grupo"].copy()
    return df, features, labels


def safe_silhouette(data, labels) -> float | None:
    # O silhouette nao funciona bem quando existe apenas um cluster
    # ou quando todos os pontos viram ruido no DBSCAN.
    unique_labels = set(labels)
    if -1 in unique_labels:
        mask = labels != -1
        filtered_data = data[mask]
        filtered_labels = labels[mask]
    else:
        filtered_data = data
        filtered_labels = labels

    distinct = set(filtered_labels)
    if len(distinct) < 2 or len(distinct) >= len(filtered_labels):
        return None

    return float(silhouette_score(filtered_data, filtered_labels))


def summarize_labels(labels) -> tuple[int, int]:
    # Resume quantos clusters validos foram encontrados e quantos pontos viraram ruido.
    label_set = set(labels)
    noise_points = int((labels == -1).sum()) if hasattr(labels, "sum") else 0
    n_clusters_found = len(label_set - {-1})
    return n_clusters_found, noise_points


def evaluate_model(dataset: str, algorithm: str, params: dict, true_labels, pred_labels, scaled_x):
    # Calcula metricas externas e internas para a configuracao atual.
    ari = float(adjusted_rand_score(true_labels, pred_labels))
    nmi = float(normalized_mutual_info_score(true_labels, pred_labels))
    silhouette = safe_silhouette(scaled_x, pred_labels)
    n_clusters_found, noise_points = summarize_labels(pred_labels)
    return ExperimentResult(
        dataset=dataset,
        algorithm=algorithm,
        params=str(params),
        ari=ari,
        nmi=nmi,
        silhouette=silhouette,
        n_clusters_found=n_clusters_found,
        noise_points=noise_points,
    )


def build_kmeans_experiments() -> list[tuple[str, dict, Callable]]:
    # Gera a grade de testes do KMeans variando numero de clusters e inicializacao.
    experiments = []
    for n_clusters in range(2, 7):
        for init in ["k-means++", "random"]:
            params = {"n_clusters": n_clusters, "init": init, "n_init": 20, "random_state": 42}
            experiments.append(
                (
                    "KMeans",
                    params,
                    lambda x, p=params: KMeans(**p).fit_predict(x),
                )
            )
    return experiments


def build_agglomerative_experiments() -> list[tuple[str, dict, Callable]]:
    # Gera a grade do agrupamento hierarquico com diferentes ligacoes.
    experiments = []
    for n_clusters in range(2, 7):
        for linkage in ["ward", "complete", "average", "single"]:
            params = {"n_clusters": n_clusters, "linkage": linkage}
            experiments.append(
                (
                    "AgglomerativeClustering",
                    params,
                    lambda x, p=params: AgglomerativeClustering(**p).fit_predict(x),
                )
            )
    return experiments


def build_dbscan_experiments() -> list[tuple[str, dict, Callable]]:
    # No DBSCAN, o comportamento depende fortemente da combinacao eps/min_samples.
    experiments = []
    for eps in [0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30, 0.35, 0.40, 0.50, 0.65, 0.80]:
        for min_samples in [3, 4, 5, 6, 8, 10]:
            params = {"eps": eps, "min_samples": min_samples}
            experiments.append(
                (
                    "DBSCAN",
                    params,
                    lambda x, p=params: DBSCAN(**p).fit_predict(x),
                )
            )
    return experiments


def run_experiments(dataset_name: str, df: pd.DataFrame, features: pd.DataFrame, true_labels: pd.Series):
    # Padroniza os dados para evitar que a escala influencie indevidamente os algoritmos.
    scaler = StandardScaler()
    scaled_x = scaler.fit_transform(features)

    # Junta em uma lista unica todas as configuracoes que serao testadas.
    experiments = (
        build_kmeans_experiments()
        + build_agglomerative_experiments()
        + build_dbscan_experiments()
    )

    results: list[ExperimentResult] = []
    best_predictions: dict[str, tuple[ExperimentResult, pd.Series]] = {}

    for algorithm, params, predictor in experiments:
        # Executa o modelo, avalia o resultado e guarda o melhor caso de cada algoritmo.
        pred_labels = pd.Series(predictor(scaled_x))
        result = evaluate_model(
            dataset=dataset_name,
            algorithm=algorithm,
            params=params,
            true_labels=true_labels,
            pred_labels=pred_labels,
            scaled_x=scaled_x,
        )
        results.append(result)

        current_best = best_predictions.get(algorithm)
        if current_best is None or ranking_key(result) > ranking_key(current_best[0]):
            best_predictions[algorithm] = (result, pred_labels)

    results_df = pd.DataFrame([r.__dict__ for r in results]).sort_values(
        by=["algorithm", "ari", "nmi", "silhouette"],
        ascending=[True, False, False, False],
    )

    # Salva o grafico dos grupos reais e o melhor agrupamento de cada algoritmo.
    plot_ground_truth(dataset_name, df)
    for algorithm, (result, pred_labels) in best_predictions.items():
        plot_clustering(dataset_name, df, algorithm, pred_labels, result)

    return results_df, best_predictions


def ranking_key(result: ExperimentResult) -> tuple[float, float, float, int]:
    # Define a prioridade de comparacao entre resultados:
    # primeiro ARI, depois NMI, depois silhouette e por fim menos ruido.
    silhouette = result.silhouette if result.silhouette is not None else float("-inf")
    return (result.ari, result.nmi, silhouette, -result.noise_points)


def plot_ground_truth(dataset_name: str, df: pd.DataFrame) -> None:
    # Mostra a distribuicao real dos grupos para servir de referencia visual.
    plt.figure(figsize=(7, 6))
    sns.scatterplot(data=df, x="x", y="y", hue="grupo", palette="tab10", s=35, linewidth=0)
    plt.title(f"{dataset_name} - grupos reais")
    plt.legend(title="grupo", loc="best")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{dataset_name}_ground_truth.png", dpi=180)
    plt.close()


def plot_clustering(
    dataset_name: str,
    df: pd.DataFrame,
    algorithm: str,
    pred_labels: pd.Series,
    result: ExperimentResult,
) -> None:
    # Plota a melhor configuracao encontrada para cada algoritmo.
    plot_df = df.copy()
    plot_df["cluster"] = pred_labels.astype(str)

    plt.figure(figsize=(7, 6))
    sns.scatterplot(data=plot_df, x="x", y="y", hue="cluster", palette="tab10", s=35, linewidth=0)
    silhouette_text = f"{result.silhouette:.3f}" if result.silhouette is not None else "n/a"
    plt.title(
        f"{dataset_name} - {algorithm}\n"
        f"ARI={result.ari:.3f} | NMI={result.nmi:.3f} | Sil={silhouette_text}"
    )
    plt.legend(title="cluster", loc="best")
    plt.tight_layout()
    safe_name = algorithm.lower().replace(" ", "_")
    plt.savefig(OUTPUT_DIR / f"{dataset_name}_{safe_name}_best.png", dpi=180)
    plt.close()


def enrich_results(results_df: pd.DataFrame) -> pd.DataFrame:
    # Converte o texto dos parametros em colunas separadas para facilitar filtros e tabelas.
    enriched = results_df.copy()
    params_series = enriched["params"].map(ast.literal_eval)

    enriched["n_clusters"] = params_series.map(lambda p: p.get("n_clusters"))
    enriched["init"] = params_series.map(lambda p: p.get("init"))
    enriched["linkage"] = params_series.map(lambda p: p.get("linkage"))
    enriched["eps"] = params_series.map(lambda p: p.get("eps"))
    enriched["min_samples"] = params_series.map(lambda p: p.get("min_samples"))
    return enriched


def save_top_hyperparameter_tables(results_df: pd.DataFrame) -> None:
    # Gera tabelas compactas com os 5 melhores cenarios por algoritmo e base.
    lines = [
        "# Resumo de Hiperparametros",
        "",
        "Esta tabela destaca os melhores cenarios testados em cada algoritmo e base.",
        "",
    ]

    for dataset in results_df["dataset"].unique():
        lines.append(f"## Base `{dataset}`")
        lines.append("")
        for algorithm in results_df["algorithm"].unique():
            subset = results_df[
                (results_df["dataset"] == dataset) & (results_df["algorithm"] == algorithm)
            ].copy()
            subset = subset.sort_values(
                by=["ari", "nmi", "silhouette"],
                ascending=[False, False, False],
            ).head(5)
            subset["ari"] = subset["ari"].map(lambda x: f"{x:.3f}")
            subset["nmi"] = subset["nmi"].map(lambda x: f"{x:.3f}")
            subset["silhouette"] = subset["silhouette"].map(
                lambda x: "n/a" if pd.isna(x) else f"{x:.3f}"
            )

            output_name = f"{dataset}_{algorithm.lower()}_top5_hyperparams.csv"
            subset.to_csv(OUTPUT_DIR / output_name, index=False)

            lines.append(f"### {algorithm}")
            lines.append("")
            lines.append("| Parametros | ARI | NMI | Silhouette | Clusters | Ruido |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for _, row in subset.iterrows():
                lines.append(
                    f"| `{row['params']}` | {row['ari']} | {row['nmi']} | {row['silhouette']} | "
                    f"{int(row['n_clusters_found'])} | {int(row['noise_points'])} |"
                )
            lines.append("")

    (OUTPUT_DIR / "hyperparameter_summary.md").write_text("\n".join(lines), encoding="utf-8")


def plot_hyperparameter_heatmaps(results_df: pd.DataFrame) -> None:
    # Os heatmaps ajudam a mostrar visualmente como o ARI muda quando alteramos os hiperparametros.
    for dataset in results_df["dataset"].unique():
        dataset_df = results_df[results_df["dataset"] == dataset]

        kmeans_df = dataset_df[dataset_df["algorithm"] == "KMeans"]
        if not kmeans_df.empty:
            pivot = kmeans_df.pivot_table(index="n_clusters", columns="init", values="ari")
            save_heatmap(pivot, f"{dataset} - KMeans (ARI)", f"{dataset}_kmeans_ari_heatmap.png")

        aggl_df = dataset_df[dataset_df["algorithm"] == "AgglomerativeClustering"]
        if not aggl_df.empty:
            pivot = aggl_df.pivot_table(index="n_clusters", columns="linkage", values="ari")
            save_heatmap(
                pivot,
                f"{dataset} - AgglomerativeClustering (ARI)",
                f"{dataset}_agglomerative_ari_heatmap.png",
            )

        dbscan_df = dataset_df[dataset_df["algorithm"] == "DBSCAN"]
        if not dbscan_df.empty:
            pivot = dbscan_df.pivot_table(index="min_samples", columns="eps", values="ari")
            pivot = pivot.reindex(sorted(pivot.index))
            pivot = pivot[sorted(pivot.columns)]
            save_heatmap(
                pivot,
                f"{dataset} - DBSCAN (ARI)",
                f"{dataset}_dbscan_ari_heatmap.png",
            )


def save_heatmap(pivot_df: pd.DataFrame, title: str, filename: str) -> None:
    # Cada celula do heatmap representa uma combinacao de hiperparametros.
    plt.figure(figsize=(8, 5))
    sns.heatmap(
        pivot_df,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        linewidths=0.5,
        cbar_kws={"label": "ARI"},
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close()


def build_hyperparameter_commentary(results_df: pd.DataFrame) -> str:
    # Resume, em linguagem textual, melhor caso, pior caso e media de ARI.
    lines = [
        "## Impacto dos hiperparametros",
        "",
        "Para facilitar a interpretacao, foram gerados heatmaps de ARI e tabelas com os 5 melhores cenarios de cada algoritmo.",
        "",
    ]

    for dataset in results_df["dataset"].unique():
        lines.append(f"### Base `{dataset}`")
        lines.append("")
        for algorithm in results_df["algorithm"].unique():
            subset = results_df[
                (results_df["dataset"] == dataset) & (results_df["algorithm"] == algorithm)
            ].copy()
            best = subset.sort_values(by=["ari", "nmi", "silhouette"], ascending=[False, False, False]).iloc[0]
            worst = subset.sort_values(by=["ari", "nmi", "silhouette"], ascending=[True, True, True]).iloc[0]
            mean_ari = subset["ari"].mean()
            lines.append(
                f"- `{algorithm}`: melhor ARI = {best['ari']:.3f} com `{best['params']}`; "
                f"pior ARI = {worst['ari']:.3f} com `{worst['params']}`; media de ARI = {mean_ari:.3f}."
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    # Define as bases do trabalho e executa todo o pipeline de analise.
    datasets = {
        "2dnormals": ROOT / "2dnormals.csv",
        "3-spiral": ROOT / "3-spiral.csv",
    }

    all_results = []
    best_rows = []

    for dataset_name, csv_path in datasets.items():
        df, features, true_labels = load_dataset(csv_path)
        results_df, best_predictions = run_experiments(dataset_name, df, features, true_labels)
        all_results.append(results_df)

        for _algorithm, (result, _) in best_predictions.items():
            best_rows.append(result.__dict__)

    all_results_df = pd.concat(all_results, ignore_index=True)
    best_df = pd.DataFrame(best_rows).sort_values(by=["dataset", "ari", "nmi"], ascending=[True, False, False])
    enriched_results_df = enrich_results(all_results_df)

    # Salva os artefatos usados no relatorio: tabelas completas, resumos e heatmaps.
    all_results_df.to_csv(OUTPUT_DIR / "all_experiment_results.csv", index=False)
    enriched_results_df.to_csv(OUTPUT_DIR / "all_experiment_results_enriched.csv", index=False)
    best_df.to_csv(OUTPUT_DIR / "best_by_algorithm.csv", index=False)
    save_top_hyperparameter_tables(enriched_results_df)
    plot_hyperparameter_heatmaps(enriched_results_df)
    (OUTPUT_DIR / "hyperparameter_commentary.md").write_text(
        build_hyperparameter_commentary(enriched_results_df),
        encoding="utf-8",
    )

    print("Melhores configuracoes por algoritmo e base:\n")
    print(best_df.to_string(index=False))


if __name__ == "__main__":
    main()
