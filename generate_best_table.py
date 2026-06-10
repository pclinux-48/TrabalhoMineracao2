from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs" / "best_by_algorithm.csv"


def main() -> None:
    df = pd.read_csv(SOURCE)

    df["Melhor configuracao"] = (
        df["params"]
        .str.replace("'", "", regex=False)
        .str.replace("{", "", regex=False)
        .str.replace("}", "", regex=False)
    )
    df["ARI"] = df["ari"].map(lambda x: f"{x:.3f}")
    df["NMI"] = df["nmi"].map(lambda x: f"{x:.3f}")
    df["Silhouette"] = df["silhouette"].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    df["Clusters encontrados"] = df["n_clusters_found"].astype(int)
    df["Ruido"] = df["noise_points"].astype(int)

    table = df[
        [
            "dataset",
            "algorithm",
            "Melhor configuracao",
            "ARI",
            "NMI",
            "Silhouette",
            "Clusters encontrados",
            "Ruido",
        ]
    ].rename(columns={"dataset": "Base", "algorithm": "Algoritmo"})

    table["Destaque"] = table.apply(
        lambda row: "Melhor da base"
        if (row["Base"] == "2dnormals" and row["Algoritmo"] == "KMeans")
        or (
            row["Base"] == "3-spiral"
            and row["Algoritmo"] in {"AgglomerativeClustering", "DBSCAN"}
        )
        else "",
        axis=1,
    )

    csv_path = ROOT / "outputs" / "tabela_melhores_resultados.csv"
    md_path = ROOT / "outputs" / "tabela_melhores_resultados.md"

    table.to_csv(csv_path, index=False)

    header = (
        "| Base | Algoritmo | Melhor configuracao | ARI | NMI | Silhouette | "
        "Clusters encontrados | Ruido | Destaque |\n"
    )
    separator = "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |\n"
    rows = "".join(
        f"| {row['Base']} | {row['Algoritmo']} | {row['Melhor configuracao']} | "
        f"{row['ARI']} | {row['NMI']} | {row['Silhouette']} | "
        f"{row['Clusters encontrados']} | {row['Ruido']} | {row['Destaque']} |\n"
        for _, row in table.iterrows()
    )
    md_path.write_text(header + separator + rows, encoding="utf-8")

    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
