set -euo pipefail
cd "$HOME"
for tool in sbatch salloc scontrol; do
    [[ "$(command -v "$tool")" = "$D/usr/bin/$tool" ]]
done
[[ -x "$D/usr/sbin/slurmstepd" ]]
cat > job.sh <<'INNER'
#!/bin/bash
set -euo pipefail
echo "$SLURM_JOB_ID $SLURM_JOB_NODELIST $(cat /proc/$PPID/comm) $PWD" | tee launch.$1
sleep 1
INNER
common=(--time=00:01:00 --partition=emulated --job-name=train-a -N2 -n2 --ntasks-per-node=1 -c1 -w v0001,v0002 --gres=gpu:8 --mem=1024M)
j=$(sbatch --parsable --no-requeue "${common[@]}" --output="$PWD/sub.log" job.sh batch)
[[ $j =~ ^[0-9]+$ ]]
for i in {1..20};do
 scontrol -o show job "$j" > "$OUT/job.txt"
 if ! grep -qE 'JobState=(RUNNING|PENDING|CONFIGURING)' "$OUT/job.txt";then break;fi
 sleep .5
done
for f in sub.log slurmd.log ctld.log;do [[ ! -f $f ]] || tail -22 "$f" >"$OUT/$f";done
if [[ -s launch.batch ]];then cat launch.batch;fi
if sinfo -h -o '%D %T'|grep -q '^4 idle$'; then
 timeout 18 salloc "${common[@]}" --no-kill --immediate=6 bash job.sh local >"$OUT/local.log" 2>&1 || true
fi
for f in launch.batch launch.local;do [[ ! -f $f ]] || cp "$f" "$OUT/";done
echo PROBE_DONE
