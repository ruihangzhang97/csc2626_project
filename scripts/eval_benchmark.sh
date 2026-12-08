#!/bin/bash
set -e
KIND=$1; CKPT=$2; BENCH=$3; BDIR=$4; OUT=$5; mkdir -p "$OUT"
if [ "$KIND" = student ]; then
  python proxyposepro/eval_student.py --student_steps 4 --config configs/student_1.3b_512_49f_eval.yaml --lora "$CKPT" --res 512 \
      --benchmark_path "$BDIR" --filter_json evaluation/benchmarks/$BENCH/w1_f49.json --out_json "$OUT/results.json" "${@:6}"
else
  python proxyposepro/eval_benchmark_multitetra.py --config configs/teacher/stage3_14b_512_49f.yaml --lora "$CKPT" --res 512 \
      --benchmark_path "$BDIR" --filter_json evaluation/benchmarks/$BENCH/w1_f49.json --out_json "$OUT/results.json" "${@:6}"
fi
python -m evaluation.evaluate_slam --uniform_root "$BDIR" --filter_json evaluation/benchmarks/$BENCH/w1_f49.json \
    --results_json "$OUT/results.json" --output "$OUT/metrics.json" --label "$KIND"
python -m evaluation.make_table --metrics_dir "$OUT"
