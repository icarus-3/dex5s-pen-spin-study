#!/usr/bin/env bash
# Put this directory next to unitree/ and IsaacLab/. Run via bash, from any cwd.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
top="$(cd "$here/.." && pwd)"
cd "$top"
phase="${1:-all}"
dest="${RESULT_ROOT:-$top/results}"
log="${LOG_ROOT:-$top/logs}"
mkdir -p "$dest" "$log"
dest="$(cd "$dest" && pwd)"
log="$(cd "$log" && pwd)"
if [[ "$(git -C unitree rev-parse HEAD)" != 0f39c6abad551d3d796b335b89b9449cfda1da9d ]]; then
    echo 'Unexpected Unitree commit' >&2
    exit 2
fi
if [[ "$(git -C IsaacLab rev-parse HEAD)" != e4df255fc38a2d1faf995774cfc4efbdf3b7936e ]]; then
    echo 'Unexpected Isaac Lab commit' >&2
    exit 2
fi
source IsaacLab/.venv/bin/activate
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$top/unitree/src:$top/unitree"
cd "$top/unitree"
logrun() {
    local name="$1"
    shift
    echo "START $name $(date -Is)"
    python -u "$@" >"$log/$name.log" 2>&1 || { tail -45 "$log/$name.log"; return 1; }
    tail -4 "$log/$name.log" | cut -c1-215
    echo "DONE $name $(date -Is)"
}
official() {
    for d in 0 1; do
        [[ ! -s "$dest/official/d$d.json" ]] || continue
        logrun "official$d" evaluate.py --checkpoint checkpoints/ref_model.pt --disturbance "$d" --out "$dest/official/d$d.json"
    done
}
record() {
    if [[ -s "$dest/bank/donors/clip_011/self.json" ]]; then return; fi
    logrun bank "$here/abc_eval.py" --mode record --num-envs 128 --seed 314159 --out "$dest/bank" --self-check --trace-rows 6
}
packed() {
    local kind="$1" seed="$2" d="$3" n="$4"
    shift 4
    local key="s${seed}_d${d}"
    local out="$dest/$kind/$key"
    if [[ -s "$out/complete.json" ]]; then echo "Completed $kind/$key"; return; fi
    local script=packed_eval.py
    if [[ "$kind" == pulse ]]; then script=pulse_eval.py; fi
    if [[ "$kind" == gate ]]; then script=gate_eval.py; fi
    if [[ "$kind" == sensitivity ]]; then script=solver_check.py; fi
    if [[ "$kind" == stress ]]; then script=stress_eval.py; fi
    logrun "${kind}_$key" "$here/$script" --bank "$dest/bank" --seed "$seed" --per-clip "$n" \
         --disturbance "$d" --out "$out" "$@"
}
primary() {
    # Rotate controller order across seeds. Each trial retains its own randomized world.
    for seed in 42 137 2026; do
        extras=(--examples 2)
        case "$seed" in
            42) groups=(C A B); extras=(--examples 4 --poses) ;;
            137) groups=(A B C) ;;
            2026) groups=(B C A) ;;
        esac
        for d in 0 1; do
            packed main "$seed" "$d" 256 --groups "${groups[@]}" "${extras[@]}"
        done
    done
}
mechanism() {
    for d in 0 1; do
        packed mechanism 6061 "$d" 256 --groups B C P J R M --examples 2
    done
}
pulse() {
    packed pulse 6607 0 128 --magnitude 1.5 --examples 2
}
gate() {
    for d in 0 1; do
        packed gate 7117 "$d" 128 --examples 2
    done
}
mass() {
    for grams in 25 47.5 70; do
        local name="m${grams}"
        local out="$dest/mass/$name"
        if [[ -s "$out/complete.json" ]]; then echo "Completed mass/$name"; continue; fi
        logrun "mass_$name" "$here/mass_eval.py" --bank "$dest/bank" --seed 8123 --per-clip 128 \
             --disturbance 0 --out "$out" --groups A B C --examples 2 --grams "$grams"
    done
}
sensitivity() {
    for d in 0 1; do
        packed sensitivity 42 "$d" 256 --groups C A B --examples 4 --poses
    done
}
stress() {
    packed stress 9209 0 128 --examples 2
}
case "$phase" in
    official) official ;;
    record) record ;;
    main) primary ;;
    mechanism) mechanism ;;
    pulse) pulse ;;
    gate) gate ;;
    mass) mass ;;
    sensitivity) sensitivity ;;
    stress) stress ;;
    all) official; record; primary; mechanism; pulse; gate; mass; sensitivity; stress ;;
    *) echo 'Run with official, record, main, mechanism, pulse, gate, mass, sensitivity, stress or all' >&2; exit 2 ;;
esac
