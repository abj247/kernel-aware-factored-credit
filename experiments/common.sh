# Sourced by the experiment scripts. Run them from the repository root.
#
#   LAUNCH=local   (default) run every command here, one after the other
#   LAUNCH=slurm   submit every command as a job of slurm/job.sbatch; SBATCH_ARGS adds options, e.g. "--partition=a100"

if [ -z "${PYTHON:-}" ]; then
  if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python; fi
fi
export PYTHON PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

# run <job name> <script> [arguments]
run() {
  local name=$1; shift
  if [ "${LAUNCH:-local}" = slurm ]; then
    mkdir -p logs
    sbatch --job-name="$name" ${SBATCH_ARGS:-} slurm/job.sbatch "$@"
  else
    echo "== $name: $*"; "$PYTHON" "$@"
  fi
}
