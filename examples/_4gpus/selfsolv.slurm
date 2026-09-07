#!/bin/bash
#SBATCH --job-name=selfsolv
#SBATCH --partition=dg50
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:4
#SBATCH --mem=64G
#SBATCH --output=selfsolv_%j.out
#SBATCH --error=selfsolv_%j.err

set -euo pipefail
module purge
module load gromacs/2023.5-gcc1320
export CONDA_PREFIX=/data/home2/dg003433/miniforge3/envs/felis
export OPAL_PREFIX="$CONDA_PREFIX"
export PATH="$CONDA_PREFIX/bin:$PATH"
export OPENMM_PLUGIN_DIR="$CONDA_PREFIX/lib/plugins"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OPENMM_CPU_THREADS=1
export OMPI_MCA_hwloc_base_binding_policy=none
export PYTHONUNBUFFERED=1

RUN_MODE=production
INPUT_DIR="$SLURM_SUBMIT_DIR/input"
RUN_DIR="$SLURM_SUBMIT_DIR/$RUN_MODE"

cd "$SLURM_SUBMIT_DIR"
/data/home2/dg003433/miniforge3/envs/felis/bin/python run_selfsolv.py \
    --mode "$RUN_MODE" \
    --input-dir "$INPUT_DIR" \
    --prepare-dir "$RUN_DIR/prepare" \
    --equil-dir "$RUN_DIR/equil" \
    --trj-dir "$RUN_DIR/trj" \
    --analysis-dir "$RUN_DIR/analysis"
