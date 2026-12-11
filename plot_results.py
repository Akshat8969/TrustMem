import csv
import os
import matplotlib.pyplot as plt
import numpy as np


def load_summary(path: str = "results/benchmark_summary.csv"):
    metrics = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            metrics[row["metric"]] = (float(row["value"]), row["notes"])
    return metrics


def load_detailed(path: str = "results/halumem_detailed.csv"):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def main() -> None:
    os.makedirs("results", exist_ok=True)
    summary = load_summary()
    detailed = load_detailed()

    plt.rcParams.update({"font.size": 11, "figure.dpi": 300})

    # Plot 1: Hallucination Rate Reduction (Raw Mem0 vs TrustMem)
    raw_hr = summary["HaluMem Raw Mem0 Hallucination Rate"][0] * 100
    tm_hr = summary["HaluMem TrustMem Hallucination Rate"][0] * 100

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(
        ["Raw Mem0 Baseline", "TrustMem (Provenance-Gated)"],
        [raw_hr, tm_hr],
        color=["#d95f02", "#1b9e77"],
        width=0.5,
    )
    ax.set_ylabel("Hallucination Rate (%)")
    ax.set_title("HaluMem Hallucination Rate: Raw Mem0 vs. TrustMem")
    ax.set_ylim(0, max(raw_hr, tm_hr, 10) * 1.25)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/fig1_hallucination_comparison.png")
    plt.close()

    # Plot 2: Provenance Score Distribution by Ground-Truth Faithfulness
    faithful_scores = [float(r["top_provenance_score"]) for r in detailed if int(r["raw_hallucinated"]) == 0]
    hall_scores = [float(r["top_provenance_score"]) for r in detailed if int(r["raw_hallucinated"]) == 1]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.boxplot(
        [faithful_scores or [0.0], hall_scores or [0.0]],
        tick_labels=["Faithful Responses", "Hallucinated Responses"],
        patch_artist=True,
        boxprops=dict(facecolor="#7570b3", alpha=0.65),
    )
    p_r = summary["Pearson r (Provenance vs Hallucination)"][0]
    s_r = summary["Spearman rho (Provenance vs Hallucination)"][0]
    ax.set_ylabel("Top Provenance Score P(m_i)")
    ax.set_title(f"Provenance Score Separation (Pearson r={p_r:.3f}, Spearman ρ={s_r:.3f})")
    plt.tight_layout()
    plt.savefig("results/fig2_provenance_distribution.png")
    plt.close()

    # Plot 3: Latency Breakdown (Mean vs P95)
    ret_lats = [float(r["retrieval_ms"]) for r in detailed]
    prov_lats = [float(r["provenance_ms"]) for r in detailed]

    labels = ["Mem0 Retrieval", "Provenance Ablation (k=3)"]
    means = [np.mean(ret_lats), np.mean(prov_lats)]
    p95s = [np.percentile(ret_lats, 95), np.percentile(prov_lats, 95)]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    b1 = ax.bar(x - width / 2, means, width, label="Mean Latency (ms)", color="#377eb8")
    b2 = ax.bar(x + width / 2, p95s, width, label="P95 Latency (ms)", color="#e41a1c")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("TrustMem Runtime Latency Overhead")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.annotate(f"{h:.0f}", xy=(b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("results/fig3_latency_overhead.png")
    plt.close()

    print("Saved 3 figures to results/: fig1_hallucination_comparison.png, fig2_provenance_distribution.png, fig3_latency_overhead.png")


if __name__ == "__main__":
    main()