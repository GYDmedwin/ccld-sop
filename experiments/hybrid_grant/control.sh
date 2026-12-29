#!/bin/bash
# Only the private q31 controller runs inside the namespace. Training stays
# in the approved outer step. Never issue outer Slurm commands from here.
set -euo pipefail
umask 077
W=$(cd "$1" && pwd -P)
d=$(cd "$2" && pwd -P)
here=$(cd "$(dirname "$0")" && pwd -P)
stage="${SOP_STAGE_DIR:?set SOP_STAGE_DIR to the staged controller environment}"
[[ $(id -u) != 0 && ${SLURM_PROCID:?} == 0 && ${SLURM_STEP_ID:?} =~ ^[0-9]+$ ]]
[[ ${SLURM_STEP_NUM_NODES:?} == 3 && -O "$W" && -O "$d" && -O "$d/result" ]]
export CCLD_BRIDGE="$d/bridge"
audit="$d/result/slurm"
mkdir "$CCLD_BRIDGE" "$audit"
t=$(mktemp -d /var/tmp/duel.XXXXXXXX)
finish() {
    local rc=$?
    trap - EXIT
    if [[ -d $t/result ]]; then cp -a "$t/result/." "$audit/" || rc=91; fi
    if [[ -s "$t/stack/isolated.hybrid/ctld.log" ]]; then
        grep -E 'SOP_ASYNC|SOP_SITE ' "$t/stack/isolated.hybrid/ctld.log" >"$audit/controller.log" || :
    fi
    printf '%s\n' "$rc" >"$CCLD_BRIDGE/exit.tmp"
    mv "$CCLD_BRIDGE/exit.tmp" "$CCLD_BRIDGE/exit"
    if [[ $t == /var/tmp/duel.???????? && -O $t && ! -L $t ]]; then rm -rf -- "$t"; fi
    exit "$rc"
}
trap finish EXIT
[[ -O "$d/control.tgz" && -f "$here/controller.py" && -O "$stage" ]]
[[ -s "$stage/stack.tgz" && -s "$stage/cpu.tgz" ]]
mkdir "$t"/{stack,torch,ft,result}
tar xzf "$d/control.tgz" -C "$t/ft"
tar xzf "$stage/stack.tgz" -C "$t/stack"
tar xzf "$stage/cpu.tgz" -C "$t/torch"
cp "$here/controller.py" "$t/ft/hybrid.py"
cd "$t/ft"
sha256sum hybrid.py "$d/control.tgz" | awk '{n=split($2,v,"/");print $1,v[n]}' >"$t/result/inputs.sha256"

# Keep the packaged files unmodified so kit.sha256 still covers the exact
# sources. Reuse the checked q31 launcher, patch and incremental build. Skip
# the unrelated CPU benchmark. Only the internal RPC directory crosses over.
sed -e 's/timeout -k 4 245 bwrap/timeout -k 4 750 bwrap --bind "$CCLD_BRIDGE" \/bridge/' \
    -e 's|/ft/cluster/inside.sh|/ft/boot.sh|' \
    -e 's/^trials=(fast-fixed0 slow-fixed0)$/trials=(hybrid)/' \
    cluster/isolated.sh >local.sh
sed -e '/^    (cd \/ft\/cpu\/host/,/^    echo BUILD_OK/c\
    sed -i "s/--time=00:03:00/--time=00:14:00/" "$D/expand.py"\
    grep -Fq -- "--time=00:14:00" "$D/expand.py"\
    sha256sum "$D/usr/sbin/slurmctld" "$D/expand.py" /ft/metastack/* > /result/versions.txt\
    echo BUILD_OK' \
    -e 's|/ft/cluster/inner.sh|/ft/start.sh|' cluster/inside.sh >boot.sh
sed -e 's/v\[0001-0013\]/v[0001-0003]/' -e 's/^num_virtual=13$/num_virtual=3/' \
    -e '/^python3 -B \/ft\/cluster\/config.py /c\
echo "1 0 unified" >"$OUT/limits"' \
    -e '/^rc=0$/,$d' cluster/inner.sh >start.sh
cat >>start.sh <<'SERVER'
cp slurm.conf "$OUT/"
python3 -B -u /ft/hybrid.py
if grep -q 'error: select_g_job_fini' ctld.log; then exit 38; fi
SERVER
grep -Fq -- '--bind "$CCLD_BRIDGE" /bridge' local.sh
grep -Fxq 'trials=(hybrid)' local.sh
grep -Fq -- '--time=00:14:00' boot.sh
grep -Fq 'sha256sum -c kit.sha256' boot.sh
grep -Fq 'echo "1 0 unified"' start.sh
grep -Fq 'NodeName=v[0001-0003]' start.sh
grep -Fxq 'num_virtual=3' start.sh
sha256sum local.sh boot.sh start.sh >>"$t/result/inputs.sha256"
bash local.sh "$t" smoke
