Benchmark of the fermionic backends: time and peak memory to reach the minimum on linear H chains (STO-3G, 1.5 Å), for spex, tcc, fqe and ffsim (through sunrise) and qulacs (through tequila).

- `fbackends_benchmark.py` – the benchmark, with two workloads: `spa-oo` (SPA + orbital optimization from the CLPOs and their edges) and `upccgsd` (UpCCGSD VQE from all angles 0 in canonical HF orbitals).
- `plot_memory.py` – the peak memory of both workloads in one figure.
- `setup_env.sh` – builds the conda env `sunrise-bench`: `bash miscellaneous/benchmark/setup_env.sh`
- `slurm_job.sh` – Slurm job running both workloads on one exclusive node.
- `fbackends_benchmark_*_sto-3g_1.5.json`, `.png` – the results (data and figures) of each workload, and `env.txt` the environment they come from (sunrise 502bca4, one node with 2x AMD EPYC 7713).

```
python miscellaneous/benchmark/fbackends_benchmark.py spa-oo          # run, writes fbackends_benchmark_spa-oo_sto-3g_1.5.json and .png
python miscellaneous/benchmark/fbackends_benchmark.py spa-oo spex     # run only spex, the other backends stay in the json
python miscellaneous/benchmark/fbackends_benchmark.py upccgsd --plot  # only the figure, from the json
SPACING=0.9 BASIS=6-31g python miscellaneous/benchmark/fbackends_benchmark.py upccgsd  # other geometry or basis
```

Each point runs alone on one physical core, so run it on an otherwise idle machine with at least as many physical cores as backends, and never mix machines in one figure.
