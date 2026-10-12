#!/usr/bin/env bash
# Build the TensorRT FP16 engine for the SCOUT slab pipeline ON the Jetson (an engine only runs on the GPU and the
# TensorRT version it was built with), then time it.
#   ./build_engine.sh                                   # scout_real_pipeline.onnx -> scout_real_pipeline_fp16.engine
#   ./build_engine.sh scout_real_pipeline_pmp.onnx      # the pruned model from notebook 04 part P
set -euo pipefail
ONNX="${1:-scout_real_pipeline.onnx}"
ENGINE="${2:-${ONNX%.onnx}_fp16.engine}"
TRTEXEC="$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)"
[ -f "$ONNX" ] || { echo "missing $ONNX"; exit 1; }
[ -f "$ONNX.data" ] || echo "note: no $ONNX.data next to the model (fine only if the weights are inside $ONNX)"

echo "== power mode (flights and timing: the MAXN SUPER mode; list the modes with: sudo nvpmodel -q --verbose)"
nvpmodel -q 2>/dev/null || echo "   run: sudo nvpmodel -q"
echo "== free memory before the build"
free -m
# The 512 MiB workspace cap keeps the build from taking most of the 8 GB. If the build is killed for memory,
# stop other programs or add a swap file; the runtime itself does not need swap.
"$TRTEXEC" --onnx="$ONNX" --saveEngine="$ENGINE" --fp16 --memPoolSize=workspace:512 --skipInference
ls -lh "$ENGINE"
echo "== the engine alone: one 384 px tile, batch 1"
"$TRTEXEC" --loadEngine="$ENGINE" --warmUp=500 --duration=10 --useSpinWait 2>&1 \
    | grep -E "Throughput|GPU Compute Time|Latency: min" || true
echo "next:"
echo "  python3 scout_pipeline_infer.py check --model $ENGINE --onnx $ONNX --images <a few frames>   # FP16 vs FP32"
echo "  python3 scout_pipeline_infer.py bench --model $ENGINE --frames 300                          # speed + flat memory"
