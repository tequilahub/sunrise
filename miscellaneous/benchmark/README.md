Benchmark of the fermionic backends: time to reach the minimum on linear H chains (STO-3G, 0.9 Å), for spex, tcc, fqe and ffsim (through sunrise) and qulacs (through tequila).

- `fbackends_benchmark.py` – the benchmark, with two workloads: `spa-oo` (SPA + orbital optimization from the pair orbitals) and `upccgsd` (UpCCGSD VQE from all angles 0).
- `setup_env.sh` – builds the conda env `sunrise-bench`: `bash miscellaneous/benchmark/setup_env.sh`
- `fbackends_benchmark_*.json`, `fbackends_benchmark_*.png` – the results (data and figure) of each workload.

```
python miscellaneous/benchmark/fbackends_benchmark.py spa-oo          # run, writes fbackends_benchmark_spa-oo.json and .png
python miscellaneous/benchmark/fbackends_benchmark.py spa-oo ffsim    # run only ffsim, the other backends stay in the json
python miscellaneous/benchmark/fbackends_benchmark.py upccgsd --plot  # only the figure, from the json
```

Each point runs alone on one physical core, so run it on an otherwise idle machine with at least as many physical cores as backends, and never mix machines in one figure.
