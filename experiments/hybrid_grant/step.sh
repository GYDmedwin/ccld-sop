#!/bin/bash
set -eo pipefail
umask 077
W=$1
pilot=$3
[[ "$SLURM_JOB_ID" == "$2" && "$SLURM_STEP_ID" =~ ^[0-9]+$ && "$SLURM_STEP_NUM_NODES" == 3 ]]
shift 3
r=$SLURM_PROCID
if [[ "$r" == 0 ]];then echo "$SLURM_STEP_ID" > "$W/step.id";fi
echo "$r $(hostname -s) $SLURM_STEP_GPUS"
[[ "$SLURM_STEP_GPUS" == 0,1,2,3,4,5,6,7 ]]
idle(){
 if ! bash "$pilot/idle";then
  cat /proc/loadavg
  /opt/hyhal/bin/hy-smi --showpids 2>&1|grep -iE "no .*pid|no .*process" || echo "unconfirmed idle"
  /opt/hyhal/bin/hy-smi --showmeminfo vram 2>/dev/null|awk '/Total Used Memory/{print $NF}'|xargs
  exit 7
 fi
}
idle
d=$(mktemp -d /tmp/ccsw.XXXXXXXX)
cd "$d"
export TMPDIR="$d" SHARED="$W/result"
tar xzf "$W/src.tgz"
mkdir result "$W/result/node-$r"
finish(){
 local rc=$?
 trap - EXIT
 if [[ $rc != 0 && $r == 0 ]]; then
    if [[ -s result/private.log ]];then tail -25 result/private.log; fi
    if [[ -n ${agent:-} ]];then kill -TERM "$agent" 2>/dev/null || :;fi
 fi
 tar -cf - --exclude='*/watch' -C result . | tar xf - -C "$W/result/node-$r" || rc=92
 if [[ "$d" == /tmp/ccsw.???????? && -O "$d" && ! -L "$d" ]];then rm -rf -- "$d";fi
 exit "$rc"
}
trap finish EXIT
g++ -std=c++17 -pthread -fPIC -O3 -Wall -Wno-sign-compare -Iinclude -I. -shared -DTEST_PRIVATE_QP net.cpp -libverbs -o librccl-net-boundary.so
if [[ "$r" == 0 ]]; then bash control.sh "$W" "$d" >result/private.log 2>&1 & ctrl=$!; fi
source "$W/env.sh"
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
[[ "${hosts[$r]}" == "$(hostname -s)" ]]
export TRIO=$(IFS=,; echo "${hosts[*]}")
[[ "$TRIO" == "$EXPECTED_TRIO" ]]
local_ip=$(ip -o -4 addr show dev eno1 | awk '{print $4}'|cut -d/ -f1)
addr(){ getent ahostsv4 "${hosts[$1]}"|awk 'NR==1{print $1}'; }
[[ $(addr "$r") == "$local_ip" ]]
export RDMA_LOCAL_IP=$local_ip MASTER_ADDR=$(addr 0) WORLD_SIZE=16 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MASTER_PORT=$((22000+(SLURM_JOB_ID+37*SLURM_STEP_ID)%8000))
unset SOP_GATE_TRIAL CCLD_SOP_LEGACY_REROUTE
unset TEST_RAIL TEST_BACKUP_GAP_US
export WORK=${HG_WORK:-800} HG_ARM=${HG_ARM:-auto}
if [[ "$HG_ARM" == stream ]]; then
  [[ "$WORK" =~ ^(256|448|576|640|672|704|800)$ ]]
  export HG_SAVE_EVERY=${HG_SAVE_EVERY:-0} HG_READY_AFTER=${HG_READY_AFTER:-0} HG_REPLY_DELAY=${HG_REPLY_DELAY:-0}
  [[ "$HG_SAVE_EVERY" =~ ^(0|64|96|128|160|256)$ && "$HG_READY_AFTER" =~ ^[0-9]{1,2}$ && "$HG_REPLY_DELAY" =~ ^[0-9]{1,2}$ ]]
  [[ $((HG_READY_AFTER+HG_REPLY_DELAY)) -lt 90 ]]
  # Enough node-local space for the real checkpoint shards and logs.
  if [[ $r == 0 ]]; then
    free=$(df -Pk . | awk 'NR==2 {print $4}')
    [[ "$free" -gt 16500000 ]]
  fi
else
  [[ "$WORK" =~ ^(256|448|576|800)$ && "$HG_ARM" =~ ^(auto|managed|stay|truncate)$ ]]
fi
echo "CONFIG $WORK $HG_ARM"
export SCENARIO=rail0slow PROFILE=rail0 CHECKPOINT="$d/state-1" PILOT="$pilot"
export HYBRID_ATTEMPT="$SLURM_JOB_ID.$SLURM_STEP_ID"
if [[ $r == 0 ]]; then
 "$PY" -B -u nodes.py & agent=$!
 "$PY" -B -u decision.py
 wait "$agent"
 unset agent
 wait "$ctrl"
else
 "$PY" -B -u nodes.py
fi
echo ALL_DONE
