from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
sys.path.append(str(ROOT.parent))
from experiment_utils import SEED, link_features, load_facebook_graph, sample_link_prediction_pairs


def precision_at_k(scores: np.ndarray, y_true: np.ndarray, k: int) -> float:
    return float(y_true[np.argsort(scores)[::-1][:k]].mean())


def sample_hard_negative_pairs(g: nx.Graph, n_positive: int = 5000):
    rng = np.random.default_rng(SEED)
    edges = np.array(list(g.edges()))
    rng.shuffle(edges)
    positives = [tuple(map(int, edge)) for edge in edges[:n_positive]]
    edge_set = {tuple(sorted(edge)) for edge in g.edges()}
    nodes = np.array(list(g.nodes()))
    negatives = []
    seen = set()
    attempts = 0
    while len(negatives) < len(positives) and attempts < n_positive * 200:
        attempts += 1
        u = int(rng.choice(nodes))
        neighbors = list(g.neighbors(u))
        if not neighbors:
            continue
        middle = int(rng.choice(neighbors))
        two_hop = list(g.neighbors(middle))
        if not two_hop:
            continue
        v = int(rng.choice(two_hop))
        if u == v:
            continue
        pair = tuple(sorted((u, v)))
        if pair in edge_set or pair in seen:
            continue
        # Hard negatives share at least one neighbor by construction.
        negatives.append((u, v))
        seen.add(pair)
    if len(negatives) < len(positives):
        raise RuntimeError("Could not sample enough hard negatives")
    pairs = positives + negatives
    y = np.array([1] * len(positives) + [0] * len(negatives))
    return pairs, y


def evaluate_setting(g: nx.Graph, pairs: list[tuple[int, int]], y: np.ndarray, setting: str) -> pd.DataFrame:
    x = link_features(g, pairs)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.35, random_state=SEED, stratify=y)
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_test_s = scaler.transform(x_test)
    model = LogisticRegression(max_iter=1000, random_state=SEED)
    model.fit(x_train_s, y_train)
    scores = {
        "common_neighbors": x_test[:, 0],
        "jaccard": x_test[:, 1],
        "adamic_adar": x_test[:, 2],
        "preferential_attachment": x_test[:, 3],
        "logistic_feature_model": model.predict_proba(x_test_s)[:, 1],
    }
    rows = []
    for name, score in scores.items():
        rows.append({
            "negative_setting": setting,
            "method": name,
            "roc_auc": roc_auc_score(y_test, score),
            "average_precision": average_precision_score(y_test, score),
            "precision_at_100": precision_at_k(score, y_test, 100),
            "precision_at_250": precision_at_k(score, y_test, 250),
            "precision_at_500": precision_at_k(score, y_test, 500),
        })
    if setting == "hard_two_hop":
        pd.DataFrame(
            {"feature": ["common_neighbors", "jaccard", "adamic_adar", "preferential_attachment", "degree_gap", "mean_clustering"], "coefficient": model.coef_[0]}
        ).sort_values("coefficient", ascending=False).to_csv(RESULTS / "hard_negative_logistic_feature_coefficients.csv", index=False)
    return pd.DataFrame(rows)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    g = load_facebook_graph()
    random_pairs, random_y = sample_link_prediction_pairs(g, n_positive=5000)
    hard_pairs, hard_y = sample_hard_negative_pairs(g, n_positive=5000)
    metrics = pd.concat(
        [
            evaluate_setting(g, random_pairs, random_y, "random_nonedge"),
            evaluate_setting(g, hard_pairs, hard_y, "hard_two_hop"),
        ],
        ignore_index=True,
    ).sort_values(["negative_setting", "roc_auc"], ascending=[True, False])
    metrics.to_csv(RESULTS / "link_prediction_metrics.csv", index=False)
    pd.DataFrame({"nodes": [g.number_of_nodes()], "edges": [g.number_of_edges()], "sampled_pairs_per_setting": [10000]}).to_csv(
        RESULTS / "dataset_summary.csv", index=False
    )

    pivot = metrics.pivot_table(index="method", columns="negative_setting", values="average_precision")
    pivot.to_csv(RESULTS / "random_vs_hard_negative_average_precision.csv")
    pivot.plot(kind="bar", figsize=(8, 4), color=["#4c78a8", "#f28e2b"])
    plt.ylabel("Average precision")
    plt.ylim(0, 1)
    plt.title("Facebook link prediction: random vs hard negatives")
    plt.tight_layout()
    plt.savefig(RESULTS / "random_vs_hard_negative_ap.png", dpi=180)
    plt.close()

    communities = list(nx.community.greedy_modularity_communities(g))
    node_to_comm = {node: idx for idx, comm in enumerate(communities) for node in comm}
    top_nodes = sorted(dict(g.degree()).items(), key=lambda item: item[1], reverse=True)[:450]
    sub = g.subgraph([node for node, _ in top_nodes])
    pos = nx.spring_layout(sub, seed=SEED)
    plt.figure(figsize=(7, 6))
    nx.draw_networkx_edges(sub, pos, alpha=0.05, width=0.4)
    nx.draw_networkx_nodes(sub, pos, node_size=14, node_color=[node_to_comm[n] for n in sub.nodes()], cmap="tab20")
    plt.axis("off")
    plt.title("SNAP Facebook graph sample")
    plt.tight_layout()
    plt.savefig(RESULTS / "facebook_graph_sample.png", dpi=180)
    plt.close()
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
