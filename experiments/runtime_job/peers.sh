#!/usr/bin/env bash
set -eo pipefail
umask 077
W=$1
[[ $SLURM_JOB_ID == "$2" && $SLURM_STEP_NUM_NODES == 2 && $5 == --peers ]]
[[ $SLURM_STEP_ID =~ ^[0-9]+$ && $SLURM_STEP_GPUS == 0,1,2,3,4,5,6,7 ]]
[[ $(hostname -s) == "${3%,*}" || $(hostname -s) == "${3#*,}" ]]
if [[ $SLURM_PROCID == 0 ]]; then echo "$SLURM_STEP_ID" > "$W/step.id"; fi
bash "$4/idle"
d=$(mktemp -d /tmp/q1.XXXXXXXX)
trap '[[ "$d" == /tmp/q1.???????? && -O "$d" && ! -L "$d" ]] && rm -rf -- "$d"' EXIT
cd "$d"
tar xzf "$W/src.tgz"
sha256sum -c inputs.sha256 --status
source "$W/env.sh"
export TMPDIR="$d"
timeout -k 3 85 "$PY" -B -u -m experiments.runtime_job.peers "$W/result" "$3"
bash "$4/idle"
