#!/bin/bash
set -eo pipefail
umask 077
W=$1
pilot=$3
[[ "$SLURM_JOB_ID" == "$2" && "$SLURM_STEP_ID" =~ ^[0-9]+$ && "$SLURM_STEP_NUM_NODES" == 2 ]] || exit 2
shift 3
r=$SLURM_PROCID
[[ $r =~ ^[01]$ && $# -ge 1 && $# -le 4 ]] || exit 2
if [[ "$r" == 0 ]];then echo "$SLURM_STEP_ID" > "$W/step.id";fi
echo "$r $(hostname -s) $SLURM_STEP_GPUS"
[[ "$SLURM_STEP_GPUS" == 0,1,2,3,4,5,6,7 ]] || exit 2
idle(){
 if ! bash "$pilot/idle";then
  cat /proc/loadavg
  /opt/hyhal/bin/hy-smi --showpids 2>&1|grep -iE "no .*pid|no .*process" || echo "unconfirmed idle"
  /opt/hyhal/bin/hy-smi --showmeminfo vram 2>/dev/null|awk '/Total Used Memory/{print $NF}'|xargs
  exit 7
 fi
}
idle
d=$(mktemp -d /tmp/ccgate.XXXXXXXX)
cd "$d"
export TMPDIR="$d" SHARED="$W/result"
mkdir result "$SHARED/node-$r"
finish(){
    local rc=$?
    trap - EXIT
    tar -cf - --exclude='*/watch' -C result . | tar xf - -C "$SHARED/node-$r" || rc=92
    if [[ "$d" == /tmp/ccgate.???????? && -O "$d" && ! -L "$d" ]]; then
        rm -rf -- "$d"
    fi
    exit "$rc"
}
trap finish EXIT
tar xzf "$W/src.tgz"
sha256sum --check --status inputs.sha256
cp inputs.sha256 result/
unset SOP_INFLIGHT
flags=(-DTEST_PRIVATE_QP -DTEST_LEGACY_CONTROL)
if [[ -f flight.h ]]; then
    flags+=(-DJOB_INFLIGHT)
    export SOP_INFLIGHT=1
fi
g++ -std=c++17 -pthread -fPIC -O3 -Wall -Wno-sign-compare -Iinclude -I. -shared "${flags[@]}" net.cpp -libverbs -o librccl-net-boundary.so
source "$d/env.sh"
# Capture several writer observations during this short validation run.
export INTERVAL_MONITOR=1
export PYTHONPATH="$d:$PYTHONPATH"
export NCCL_NET_PLUGIN="$d/librccl-net-boundary.so" NCCL_NET=NativeIB NCCL_IB_HCA=shca_0
export NCCL_MIN_NCHANNELS=1 NCCL_MAX_NCHANNELS=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export NCCL_BUFFSIZE=4194304 NCCL_NET_GDR_LEVEL=LOC RDMA_PATHS=4 RDMA_BALANCE=1
sha256sum librccl-net-*.so net.cpp rdma_observer.h native/{net_ib.cc,data_path.inc} >result/plugin.sha256
set -u
sha256sum "$CCLD_LIB" "$CCLD_HOME/tools/ccld-deploy/follow.py" "$MEGATRON/megatron/core/pipeline_parallel/schedules.py" |awk '{n=split($2,p,"/");print $1,p[n]}' >result/build.sha256
mapfile -t hosts < <(scontrol show hostnames "$SLURM_STEP_NODELIST")
[[ ${#hosts[@]} == 2 && "${hosts[$r]}" == "$(hostname -s)" ]] || exit 2
[[ "${hosts[0]},${hosts[1]}" == "$EXPECTED_PAIR" ]] || exit 2
local_ip=$(ip -o -4 addr show dev eno1 | awk '{print $4}' | cut -d/ -f1)
addr(){ getent ahostsv4 "${hosts[$1]}" | awk 'NR==1{print $1}'; }
[[ -n "$local_ip" && $(addr "$r") == "$local_ip" ]] || exit 2
export RDMA_LOCAL_IP=$local_ip RDMA_PEER_IP=$(addr "$((1-r))")
[[ -n "$RDMA_PEER_IP" && "$RDMA_PEER_IP" != "$RDMA_LOCAL_IP" ]] || exit 2
export MASTER_ADDR=$(addr 0) WORLD_SIZE=16 NODE_RANK=$r
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PHASE=stay WORK=7
unset TEST_RAIL TEST_BACKUP_GAP_US
if [[ $r == 1 ]]; then export TEST_RAIL=0; fi
# The runner binds the attempt to job.step.port. Its peer channel uses port+1.
port=$((22000+(SLURM_JOB_ID+37*SLURM_STEP_ID)%8000))
for trial in "$@"; do
    [[ $trial =~ ^(legacy|job|deny|hold|serial|urgent|eager|probe|fan)[1-9]$ ]] || exit 2
    [[ -z ${SOP_INFLIGHT:-} || $trial =~ ^(legacy|job|serial|urgent|eager|probe|fan)[1-9]$ ]] || exit 2
    [[ -n ${SOP_INFLIGHT:-} || ! $trial =~ ^(serial|urgent|eager|probe|fan) ]] || exit 2
    port=$((port+2))
    export MASTER_PORT=$port SOP_GATE_TRIAL="$trial" CHECKPOINT="$d/state-$trial"
    mkdir "$CHECKPOINT"
    export CCLD_SOP_LEGACY_REROUTE=0
    unset CCLD_RX_TRACE CCLD_RX_FAN
    if [[ $trial =~ ^(probe|fan) ]]; then export CCLD_RX_TRACE=1; fi
    if [[ $trial == fan* ]]; then export CCLD_RX_FAN=1; fi
    if [[ $trial == legacy* ]]; then export CCLD_SOP_LEGACY_REROUTE=1; fi
    idle
    echo "BEGIN $trial $SLURM_JOB_ID.$SLURM_STEP_ID.$MASTER_PORT $(date -Is)"
    timeout -k 10 265 "$PY" -B -u runner.py "$trial"
    echo "DONE $trial $(date -Is)"
    sleep 6
    idle
done
echo ALL_DONE
