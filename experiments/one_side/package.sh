#!/bin/bash
# Stage source only. No SSH, submission, cancellation or resource management here.
set -euo pipefail
umask 077
dest=$1
prior=$2
[[ ! -e "$dest" && -f "$prior" ]]
exp=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$exp/../.." && pwd -P)
base="$repo/../outputs"
python3.12 -B "$repo/tools/prepare_cm.py"
python3.12 - "$prior" <<'PY'
import sys,json
assert isinstance(json.load(open(sys.argv[1])),list)
PY
mkdir -p "$dest/hcu-training-reliability"
cp -R "$repo"/.build/cluster_manager "$dest/hcu-training-reliability/"
cp -R "$repo"/{tools,adapters,ccld_sop} "$base"/CCLD-Runtime/cc-runtime "$dest/"
cp -R "$base"/CCLD-RDMA-Balance/experiment/{include,native,native_abi.h,checkpoint.py} "$dest/"
cp "$exp"/{boundary.py,decision.py,live.py,runner.py,train.py,net.cpp,rdma_observer.h,LICENSE.txt,env.sh,reuse.sh,step.sh} "$dest/"
cp "$prior" "$dest/prior.json"
COPYFILE_DISABLE=1 tar --exclude=__pycache__ -czf "$dest.tgz" -C "$dest" .
