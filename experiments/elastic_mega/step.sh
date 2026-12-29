#!/bin/bash
set -eo pipefail
umask 077
W=$1
pilot=$3
r=$SLURM_PROCID
count=2
if [[ -n ${EXPECTED_TRIO:-} ]]; then
    count=3
    export TRIO="$EXPECTED_TRIO" EXPECTED_PAIR="${EXPECTED_TRIO%,*}"
    export HYBRID_ATTEMPT="$SLURM_JOB_ID.$SLURM_STEP_ID" PILOT="$pilot"
    export HG_READY_AFTER=${HG_READY_AFTER:-10} HG_REPLY_DELAY=${HG_REPLY_DELAY:-0}
    export GROW_END=${GROW_END:-900} GROW_SAVE=${GROW_SAVE:-32}
    export GROW_WIDTH=${GROW_WIDTH:-1024} GROW_SEQ=${GROW_SEQ:-512}
else
    [[ "$4" == elastic ]]
fi
[[ "$SLURM_JOB_ID" == "$2" && "$SLURM_STEP_ID" =~ ^[0-9]+$ && "$SLURM_STEP_NUM_NODES" == "$count" ]]
[[ "$r" =~ ^[012]$ && "$r" -lt "$count" && "$SLURM_STEP_GPUS" == 0,1,2,3,4,5,6,7 ]]
if [[ $r == 0 ]]; then echo "$SLURM_STEP_ID" >"$W/step.id"; fi
bash "$pilot/idle"
d=$(mktemp -d /tmp/elastic.XXXXXXXX)
cd "$d"
export TMPDIR="$d" SHARED="$W/result"
mkdir result "$SHARED/node-$r"
finish(){
    local rc=$?
    trap - EXIT
    tar -cf - -C result . | tar xf - -C "$SHARED/node-$r" || rc=92
    if [[ "$d" == /tmp/elastic.???????? && -O "$d" && ! -L "$d" ]]; then
        rm -rf -- "$d"
    fi
    exit "$rc"
}
trap finish EXIT
tar xzf "$W/src.tgz"
sha256sum --check --status inputs.sha256
cp inputs.sha256 result/
if [[ $count == 3 && $r == 0 ]];then
    bash control.sh "$W" "$d" >result/private.log 2>&1 & ctrl=$!
fi
source "$d/env.sh"
export PYTHONPATH="$d:$PYTHONPATH" CCLD_SOP_Q2=plan
unset NCCL_NET NCCL_NET_PLUGIN TEST_RAIL
export NCCL_IB_HCA=shca_0 NCCL_DEBUG=WARN NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1
export NCCL_CCLD_OUT_DIR="$d/recordings"
mkdir "$NCCL_CCLD_OUT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -u
mapfile -t hosts < <(scontrol show hostnames "$SLURM_STEP_NODELIST")
[[ ${#hosts[@]} == "$count" && "${hosts[$r]}" == "$(hostname -s)" ]]
[[ "${hosts[0]},${hosts[1]}" == "$EXPECTED_PAIR" ]]
addr(){ getent ahostsv4 "${hosts[$1]}"|awk 'NR==1{print $1}'; }
[[ $(addr "$r") == "$(ip -o -4 addr show dev eno1 | awk '{print $4}' | cut -d/ -f1)" ]]
export MASTER_ADDR=$(addr 0) MASTER_PORT=$((22000+(SLURM_JOB_ID+37*SLURM_STEP_ID)%8000))
export WORK=6 DROP_RANK=${DROP_RANK:-11}
sha256sum "$CCLD_LIB" "$MEGATRON/megatron/core/pipeline_parallel/schedules.py" |awk '{n=split($2,p,"/");print $1,p[n]}' >result/build.sha256
bash "$pilot/idle"
if [[ $count == 3 ]]; then
    [[ "${hosts[0]},${hosts[1]},${hosts[2]}" == "$TRIO" ]]
    timeout -k 8 603 "$PY" -B -u online.py
    if [[ $r == 0 ]];then wait "$ctrl";fi
else
    timeout -k 8 530 "$PY" -B -u driver.py
fi
sleep 5
for i in {1..9};do if bash "$pilot/idle";then echo ALL_DONE;exit 0; fi; sleep 3;done
exit 17
