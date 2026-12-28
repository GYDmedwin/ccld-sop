#!/bin/bash
# A short training step, or a two-host read-only replay, in an active test job.
set -euo pipefail
umask 077
W=$(pwd -P)
j=$1
pair=$2
shift 2
count=1
cpus=24
memory=80G
if [[ $# == 1 && $1 == --peers ]]; then
    [[ $pair =~ ^[[:alnum:]-]+,[[:alnum:]-]+$ && ${pair%,*} != "${pair#*,}" ]]
    count=2
    cpus=2
    memory=6G
else
    [[ $# -gt 0 && $# -le 5 && $pair =~ ^[[:alnum:]-]+$ ]]
    for trial in "$@"; do [[ $trial =~ ^(control|slow|hang|crash)-(dp|tp|pp)[0-7]$ ]]; done
fi
mkdir result
[[ $j =~ ^[0-9]+$ ]]
pilot="${SOP_PILOT_DIR:?set SOP_PILOT_DIR to the existing allocation coordination directory}"
[[ -O "$pilot/train.lock" && ! -L "$pilot/train.lock" && -O "$pilot/idle" && ! -L "$pilot/idle" ]]
exec 9>>"$pilot/train.lock"
flock -n 9 || { echo PROJECT_BUSY; exit 41; }
export TMPDIR="${SOP_TMPDIR:-$(dirname "$pilot")}"
check(){
 local info steps acct raw ns n line members
 info=$(squeue -h -j "$j" -u "$(id -un)" -t RUNNING -o "%i %j %N")
 read -r id name ns <<<"$info"
 [[ "$id" == "$j" && "$name" == test && -n "$ns" ]]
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
common=(--jobid="$j" --exact --immediate=10 --mpi=none --input=none -N"$count" -n"$count" --ntasks-per-node=1 -w "$pair" --gres=dcu:8 --kill-on-bad-exit=1)

timeout -k 3 45 srun "${common[@]}" -l -c1 --mem=1G --time=00:00:40 --job-name=rt-ro bash -c '
set -euo pipefail
echo "NODE $(hostname -s) $SLURM_STEP_ID"; cat /proc/loadavg
if [[ $SLURM_PROCID == 0 ]]; then echo "$SLURM_STEP_ID" > "$2/check.id"; fi
h=/opt/hyhal/bin/hy-smi
for i in 1 2; do
 bash "$1/idle"
 "$h" --showpids 2>&1 |grep -iE "No (KFD PIDs?|KFD processes|compute processes?|active PIDs?)"
 "$h" --showmeminfo vram 2>/dev/null | grep "Total Used Memory" | awk "{print \$NF}" |xargs
 [[ $i == 2 ]] || sleep 2
done
df -h /tmp
' _ "$pilot" "$W"
# The accounting service can still list the completed device probe as active.
sid=$(cat check.id)
[[ $sid =~ ^[0-9]+$ ]]
for i in {1..10}; do
    probe=$(sacct -nP -j "$j.$sid" -o JobID,State)
    grep -Fxq "$j.$sid|COMPLETED" <<<"$probe" && break
    sleep 2
done
grep -Fx "$j.$sid|COMPLETED" <<<"$probe"
check
rc=0
timeout -k 10 425 srun "${common[@]}" -c"$cpus" --mem="$memory" --time=00:07:00 --job-name=mega-q1 bash step.sh "$W" "$j" "$pair" "$pilot" "$@" >job.log 2>&1 || rc=$?
echo STEP_EXIT=$rc
[[ $(squeue -h -j "$j" -u "$(id -un)" -t RUNNING -o %j | awk '{print $1}') == test ]]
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
