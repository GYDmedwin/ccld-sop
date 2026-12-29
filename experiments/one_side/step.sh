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
trap 'cp -a result/. "$W/result/node-$r/" && [[ "$d" == /tmp/ccsw.???????? && -O "$d" ]] && rm -rf -- "$d"' EXIT
g++ -std=c++17 -pthread -fPIC -O3 -Wall -Wno-sign-compare -Iinclude -I. -shared -DTEST_PRIVATE_QP net.cpp -libverbs -o librccl-net-boundary.so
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
# The optional pacing is restricted to switched sends from the affected host.
# Keep the comparison profile identical for the healthy paths before and after.
export WORK=$1 SCENARIO=$2
export PROFILE=${SCENARIO%slow}
[[ "$SCENARIO" =~ ^rail[0-3](slow)?$ ]]
echo "Scenario $SCENARIO, $WORK remaining updates"
shift 2
[[ "$WORK" =~ ^[0-9]+$ && "$WORK" -ge 32 && "$WORK" -le 3200 && "$PROFILE" =~ ^rail[0-3]$ ]]
echo "import precheck"
"$PY" -B -c 'from live import manager; import boundary; import decision'
syncphase(){
 echo "$1" > "$W/$1.$r"
 for i in {1..1200};do
   if [[ $(cat "$W/$1.0") == "$1" && $(cat "$W/$1.1") == "$1" && $(cat "$W/$1.2") == "$1" ]];then return; fi
   sleep .25
 done
 echo timeout "$1";exit 35
}
index=0
for id in "$@";do
  if [[ "$id" == auto[0-9] && "$index" -gt 0 ]]; then
    # First execute CM's choice, then run its counterfactual on a fresh copy.
    for i in {1..80};do
       selected=$(cat "$SHARED/selected")
       if [[ "$selected" == "stay" || "$selected" == "stop" ]];then break;fi
       sleep .2
    done
    case "$selected.$index" in
      stay.1) id=stop2 ;;
      stay.2) id=resume2 ;;
      stop.1) id=resume1 ;;
      stop.2) id=stay2 ;;
      *) exit 76;;
    esac
  fi
  [[ "$id" =~ ^(stay|stop|resume|auto)[0-9]$ ]]
  export PHASE=${id%?} CHECKPOINT="$d/state-${id: -1}"
  index=$((index+1))
  export MASTER_PORT=$((MASTER_PORT+2))
  peer=1
  [[ "$PHASE" != resume ]] || peer=2
  unset TEST_RAIL
  if [[ $r == 1 && "$peer" == 1 ]];then
    export TEST_RAIL=${PROFILE: -1}
    if [[ "$SCENARIO" == *slow ]];then export TEST_BACKUP_GAP_US=4000;fi
  fi
  idle
  if [[ $r == 2 ]];then hostname -s > "$SHARED/standby";fi
  syncphase "ready.$index"
  echo "BEGIN $id $(date -Is)"
  if [[ $r == 0 || $r == "$peer" ]];then
    if [[ $r == 0 ]];then export NODE_RANK=0 RDMA_PEER_IP=$(addr "$peer");else export NODE_RANK=1 RDMA_PEER_IP=$MASTER_ADDR;fi
    [[ -n "$RDMA_PEER_IP" && "$RDMA_PEER_IP" != "$RDMA_LOCAL_IP" ]]
    timeout -k 10 265 "$PY" -B -u runner.py "$id"
  fi
  echo "DONE $id $(date -Is)"
  syncphase "done.$index"
  sleep 6
  idle
done
echo ALL_DONE
