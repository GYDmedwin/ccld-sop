#!/bin/bash
# Reuse exactly one externally authorized job. All allocation changes are private.
set -euo pipefail
umask 077
W=$(pwd -P)
j=$1
pair=$2
# A fallback must be explicitly selected for a checked job. Never discover
# or switch allocations from inside this script.
parent=${HG_PARENT:-test}
[[ "$parent" == test || "$parent" == rg_train ]]
[[ $j =~ ^[0-9]+$ && $pair =~ ^[a-z0-9]+,[a-z0-9]+,[a-z0-9]+$ ]]
pilot="${SOP_PILOT_DIR:?set SOP_PILOT_DIR to the existing allocation coordination directory}"
[[ -O "$pilot/train.lock" && ! -L "$pilot/train.lock" && -O "$pilot/idle" && ! -L "$pilot/idle" ]]
exec 9>>"$pilot/train.lock"
flock -n 9 || { echo PROJECT_BUSY; exit 41; }
export TMPDIR="${SOP_TMPDIR:-$(dirname "$pilot")}"
check(){
 local info steps acct raw ns n line members
 info=$(squeue -h -j "$j" -u "$(id -un)" -t RUNNING -o "%i %j %N")
 read -r id name ns <<<"$info"
 [[ "$id" == "$j" && "$name" == "$parent" && -n "$ns" ]]
 echo "PARENT $info"
 members=$(scontrol show hostnames "$ns")
 raw=$(scontrol -o show step "$j")
 [[ "$raw" == *"StepId=$j."* ]]
 steps=$(awk '/StepId=/ {id="";list="";for(i=1;i<=NF;i++){if($i~/^StepId=/)id=substr($i,8);if($i~/^NodeList=/)list=substr($i,10)} if(!id||!list)exit 1; print id,list}' <<<"$raw")
 steps+=$'\n'$(squeue -s -h -j "$j" -o "%i %N")
 acct=$(sacct -nP -j "$j" -o JobID,State,NodeList)
 steps+=$'\n'$(awk -F'|' '$1~/[.][0-9]+$/ && $2~/^(RUNNING|COMPLETING|CONFIGURING|SUSPENDED)$/ {print $1,$3}' <<<"$acct")
 echo "$steps"
 for n in ${pair//,/ }; do
    grep -Fxq "$n" <<<"$members"
    while read -r id ns; do
      [[ -z "$id" || "$id" == *.extern ]] && continue
      [[ -n "$ns" ]]
      line=$(scontrol show hostnames "$ns")
      if grep -Fxq "$n" <<<"$line"; then echo "OCCUPIED $n $id"; exit 42;fi
    done <<<"$steps"
    scontrol -o show node "$n" | awk '{for(i=1;i<=NF;i++){
      if($i~/^(NodeName|State|CPULoad|FreeMem|AllocTRES)=/)printf "%s ",$i;
      if($i~/^CPULoad=[0-9]/)a=substr($i,9)+0<15;if($i~/^FreeMem=/)b=substr($i,9)+0>155000;if($i~/^State=ALLOCATED$/)c=1}}END{print "";exit !(a&&b&&c)}'
 done
}
check
common=(--jobid="$j" --exact --immediate=10 --mpi=none --input=none -N3 -n3 --ntasks-per-node=1 -w "$pair" --gres=dcu:8 --kill-on-bad-exit=1)
timeout -k 3 52 srun "${common[@]}" -l -c1 --mem=1G --time=00:00:45 --job-name=hg-check bash -c 'set -euo pipefail
if [[ "$SLURM_PROCID" == 0 ]];then echo "$SLURM_STEP_ID" >"$2/check.id"; fi
echo "PROBE $SLURM_STEP_ID $(hostname -s) $SLURM_STEP_GPUS"
for i in 1 2; do bash "$1/idle"; cat /proc/loadavg; /opt/hyhal/bin/hy-smi --showpids 2>&1|grep -iE "no .*pid|no .*process"; /opt/hyhal/bin/hy-smi --showmeminfo vram 2>/dev/null | grep "Total Used Memory"|awk "{print \$NF}" |xargs; if [[ $i == 1 ]];then sleep 2;fi;done
for n in 0 1 2 3;do p=/sys/class/infiniband/shca_$n/ports/1;echo "shca_$n $(cat "$p"/{state,rate,link_layer,lid}|xargs)"; [[ $(cat "$p/state") == *ACTIVE ]];done
df -h /tmp /var/tmp;ls /usr/include/infiniband/verbs.h;command -v g++ bwrap
' _ "$pilot" "$W"
probe=$(cat check.id)
[[ $probe =~ ^[0-9]+$ ]]
for i in {1..12};do
  state=$(sacct -nP -j "$j.$probe" -o JobID,JobName,State,ExitCode)
  if [[ "$state" == "$j.$probe|hg-check|COMPLETED|0:0" ]];then break;fi
  sleep 1
done
echo "$state"
[[ "$state" == "$j.$probe|hg-check|COMPLETED|0:0" ]]
if [[ ${3:-} == check ]]; then exit; fi
check
mkdir result
for n in 0 1 2; do
 for k in {0..13}; do touch "result/in-$n-$k" "result/out-$n-$k";done
done
export EXPECTED_TRIO="$pair"
rc=0
timeout -k 10 657 srun "${common[@]}" -l -c64 --mem=146G --time=00:10:45 --job-name=ccld-handoff bash step.sh "$W" "$j" "$pilot" >job.log 2>&1 || rc=$?
echo STEP_EXIT=$rc
[[ $(squeue -h -u "$(id -un)" -t RUNNING -j "$j" -o '%j' |awk '{print $1}') == "$parent" ]]
echo PARENT_STILL_RUNNING
if [[ -s step.id ]]; then
 sid=$(cat step.id)
 [[ $sid =~ ^[0-9]+$ ]]
 for i in {1..8};do
   sacct -j "$j.$sid" -nP -o JobID,State,Elapsed,AllocTRES,ExitCode,NodeList > accounting.txt
   if grep -Eq '(COMPLETED|FAILED|CANCELLED|TIMEOUT)' accounting.txt; then break; fi
   sleep 2
 done
 cat accounting.txt
fi
exit "$rc"
