#!/bin/bash -l
# Both workloads on one exclusive node (here 2x AMD EPYC 7713, 1 TB, 8 cores per L3):
# every point pinned to its own core, one core per L3, spa-oo on socket 0, upccgsd on socket 1.
# Submit from miscellaneous/benchmark after setup_env.sh (SPACING / BASIS from the environment, default 1.5 / sto-3g):
#   sbatch slurm_job.sh   (add the partition and account of your cluster)
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=0-06:00:00
#SBATCH --job-name=fbench
#SBATCH --output=%x_%j.log
# conda must be on PATH (e.g. module load of your cluster)
eval "$(conda shell.bash hook)"
conda activate sunrise-bench
cd "$SLURM_SUBMIT_DIR"
hostname; lscpu | grep -E "Model name|L3|Socket|Thread"
python -c "import sunrise, tequila; print(sunrise.__file__, tequila.__version__)"
CORE_OFFSET=0 CORE_STRIDE=8 python -u fbackends_benchmark.py spa-oo > spa-oo_${SLURM_JOB_ID}.out 2>&1 &
CORE_OFFSET=64 CORE_STRIDE=8 python -u fbackends_benchmark.py upccgsd > upccgsd_${SLURM_JOB_ID}.out 2>&1 &
wait
