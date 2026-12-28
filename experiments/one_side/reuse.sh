set -euo pipefail
j=$(squeue -h -u "$(id -un)" -t RUNNING -o "%i %j"|awk '$2=="test"{print $1;exit}')
[[ "$j" =~ ^[0-9]+$ ]]
[[ $j == "$1" ]]
shift
W=$(pwd -P)
mkdir result
touch result/standby result/selected
for k in {1..5}; do touch {ready,done}.$k.{0,1,2}; done
umask 077
pair="${SOP_NODES:?set SOP_NODES to three authorized comma-separated node names}"
[[ $pair =~ ^[[:alnum:]_.-]+,[[:alnum:]_.-]+,[[:alnum:]_.-]+$ ]]
IFS=, read -r first second third <<<"$pair"
[[ "$first" != "$second" && "$second" != "$third" && "$first" != "$third" ]]
pilot="${SOP_PILOT_DIR:?set SOP_PILOT_DIR to the existing allocation coordination directory}"
test -O "$pilot/train.lock" && test ! -L "$pilot/train.lock" && test -O "$pilot/idle" || exit 2
exec 9>>"$pilot/train.lock"
flock -n 9 || exit 41
export TMPDIR="${SOP_TMPDIR:-$(dirname "$pilot")}"
check(){
 [[ $(squeue -h -u "$(id -un)" -t RUNNING -j "$j" -o '%j' | awk '{print $1}') == test ]]
 names=$(squeue -h -j "$j" -o '%N')
 raw=$(scontrol -o show step "$j")
 [[ "$raw" == *"StepId=$j."* ]]
 steps=$(awk '/StepId=/{
   step=""; ns="";
   for(i=1;i<=NF;i++) {
     if($i~/^StepId=/) step=substr($i,8);
     if($i~/^NodeList=/) ns=substr($i,10);
   }
   if (!step || !ns) exit 1;
   print step,ns
 }' <<<"$raw")
 for n in ${pair//,/ };do
  scontrol show hostnames "$names" | grep -Fx "$n"
  scontrol show node -o "$n" | tr ' ' '\n'|grep -E '^(State|FreeMem|CPULoad)='
  while read -r i ns;do
   [[ -z "$i" || "$i" == *.extern || "$i" == *.batch ]] && continue
   nodes=$(scontrol show hostnames "$ns")
   if grep -Fx "$n" <<<"$nodes"; then echo BUSY; exit 42;fi
  done <<<"$steps"
 done
}
check
common=(--jobid="$j" --overlap --exact --immediate=10 --mpi=none --input=none -N3 -n3 --ntasks-per-node=1 -w "$pair" --gres=dcu:8 --kill-on-bad-exit=1)
timeout -k 3 54 srun "${common[@]}" -l -c1 --mem=1G --time=00:00:45 --job-name=q23-check bash -c 'set -euo pipefail
hostname -s
for i in 1 2; do bash "$1/idle"; cat /proc/loadavg; /opt/hyhal/bin/hy-smi --showpids 2>&1|grep -iE "no .*pid|no .*process"; /opt/hyhal/bin/hy-smi --showmeminfo vram 2>/dev/null | grep "Total Used Memory"|awk "{print \$NF}" |xargs; if [[ $i == 1 ]];then sleep 2;fi;done
for n in 0 1 2 3;do p=/sys/class/infiniband/shca_$n/ports/1;echo "shca_$n $(cat "$p"/{state,rate,link_layer,lid}|xargs)"; [[ $(cat "$p/state") == *ACTIVE ]];done
df -h /tmp;ls /usr/include/infiniband/verbs.h;command -v g++
' _ "$pilot"
check
echo "test $j / $pair"
export EXPECTED_TRIO="$pair"
rc=0
timeout -k 10 398 srun "${common[@]}" -l -c64 --mem=146G --time=00:06:30 --job-name=ccsw bash step.sh "$W" "$j" "$pilot" "$@" >job.log 2>&1 || rc=$?
echo STEP_EXIT=$rc
[[ $(squeue -h -u "$(id -un)" -t RUNNING -j "$j" -o '%j' |awk '{print $1}') == test ]]
echo PARENT_STILL_RUNNING
J=$j

if [[ -s step.id ]]; then
    sid=$(cat step.id)
    [[ $sid =~ ^[0-9]+$ ]]
    for i in {1..8};do
        sacct -j "$J.$sid" -nP -o JobID,State,Elapsed,AllocTRES,ExitCode,NodeList > accounting.txt
        if grep -Eq '(COMPLETED|FAILED|CANCELLED|TIMEOUT)' accounting.txt; then break; fi
        sleep 2
    done
    cat accounting.txt
fi
exit "$rc"
