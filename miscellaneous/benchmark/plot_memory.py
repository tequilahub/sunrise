"""Peak memory per point of both workloads, side by side.

    python plot_memory.py fbackends_benchmark_spa-oo_sto-3g_1.5.json fbackends_benchmark_upccgsd_sto-3g_1.5.json \\
        fbackends_benchmark_memory_sto-3g_1.5.png
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {
    "spex": "#d62728",
    "tcc": "#1f77b4",
    "fqe": "#2ca02c",
    "ffsim": "#ff7f0e",
    "qulacs": "#9467bd",
}
TITLES = ["SPA + orbital optimization", "UpCCGSD"]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, path, title in zip(axes, sys.argv[1:3], TITLES):
    results = json.loads(Path(path).read_text())
    for backend, rows in results.items():
        done = [r for r in rows if "peak_mib" in r]
        ax.plot(
            [r["n"] for r in done],
            [r["peak_mib"] / 1024 for r in done],
            "-o",
            color=COLORS[backend],
            label=backend,
        )
    ax.set_yscale("log")
    ax.set_xticks(
        sorted({r["n"] for rows in results.values() for r in rows if "peak_mib" in r})
    )
    ax.set_xlabel("number of H atoms")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3, which="both", lw=0.4)
axes[0].set_ylabel("peak memory [GiB]")
axes[0].legend()
fig.tight_layout()
fig.savefig(sys.argv[3], dpi=150)
