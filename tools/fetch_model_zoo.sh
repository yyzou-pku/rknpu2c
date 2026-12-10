#!/usr/bin/env bash
# Download all ONNX models from https://github.com/airockchip/rknn_model_zoo
# into models/rknn_model_zoo/ (gitignored) for compiler coverage and regression testing.
#
# Usage:
#   ./tools/fetch_model_zoo.sh           # download all ONNX models (resumable, 6-way parallel)
#   ./tools/fetch_model_zoo.sh yolo      # download only entries matching "yolo"

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${REPO_ROOT}/models/rknn_model_zoo"
BASE_URL="https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples"
FILTER="${1:-}"

# Format: "<local_rel_path>|<remote_rel_path>"
MODELS=(
  "LPRNet/lprnet.onnx|LPRNet/lprnet.onnx"
  "PPOCR/ppocrv4_det.onnx|PPOCR/ppocrv4_det.onnx"
  "PPOCR/ppocrv4_rec.onnx|PPOCR/ppocrv4_rec.onnx"
  "RetinaFace/RetinaFace_mobile320.onnx|RetinaFace/RetinaFace_mobile320.onnx"
  "clip/clip_images.onnx|clip/clip_images.onnx"
  "clip/clip_text.onnx|clip/clip_text.onnx"
  "lite_transformer/lite-transformer-encoder-16.onnx|lite_transformer/lite-transformer-encoder-16.onnx"
  "lite_transformer/lite-transformer-decoder-16.onnx|lite_transformer/lite-transformer-decoder-16.onnx"
  "mms_tts/mms_tts_eng_encoder_200.onnx|mms_tts/mms_tts_eng_encoder_200.onnx"
  "mms_tts/mms_tts_eng_decoder_200.onnx|mms_tts/mms_tts_eng_decoder_200.onnx"
  "mobilenet/mobilenetv2-12.onnx|MobileNet/mobilenetv2-12.onnx"
  "mobilesam/mobilesam_encoder_tiny.onnx|mobilesam/mobilesam_encoder_tiny.onnx"
  "mobilesam/mobilesam_decoder.onnx|mobilesam/mobilesam_decoder.onnx"
  "ppseg/pp_liteseg_cityscapes.onnx|ppseg/pp_liteseg_cityscapes.onnx"
  "ppyoloe/ppyoloe_s.onnx|ppyoloe/ppyoloe_s.onnx"
  "resnet/resnet50-v2-7.onnx|ResNet/resnet50-v2-7.onnx"
  "wav2vec2/wav2vec2_base_960h_20s.onnx|wav2vec2/wav2vec2_base_960h_20s.onnx"
  "whisper/whisper_encoder_base_20s.onnx|whisper/whisper_encoder_base_20s.onnx"
  "whisper/whisper_decoder_base_20s.onnx|whisper/whisper_decoder_base_20s.onnx"
  "yamnet/yamnet_3s.onnx|yamnet/yamnet_3s.onnx"
  "yolo11/yolo11n.onnx|yolo11/yolo11n.onnx"
  "yolo26/yolo26s.onnx|yolo26/yolo26s.onnx"
  "yolo_world/yolo_world_v2s.onnx|yolo_world/yolo_world_v2s.onnx"
  "yolov10/yolov10n.onnx|yolov10/yolov10n.onnx"
  "yolov10/yolov10s.onnx|yolov10/yolov10s.onnx"
  "yolov5/yolov5s_relu.onnx|yolov5/yolov5s_relu.onnx"
  "yolov5_seg/yolov5s-seg.onnx|yolov5_seg/yolov5s-seg.onnx"
  "yolov6/yolov6n.onnx|yolov6/yolov6n.onnx"
  "yolov7/yolov7-tiny.onnx|yolov7/yolov7-tiny.onnx"
  "yolov8/yolov8n.onnx|yolov8/yolov8n.onnx"
  "yolov8_obb/yolov8n-obb.onnx|yolov8_obb/yolov8n-obb.onnx"
  "yolov8_pose/yolov8n-pose.onnx|yolov8_pose/yolov8n-pose.onnx"
  "yolov8_seg/yolov8s-seg.onnx|yolov8_seg/yolov8s-seg.onnx"
  "yolox/yolox_s.onnx|yolox/yolox_s.onnx"
  "zipformer/encoder-epoch-99-avg-1.onnx|zipformer/encoder-epoch-99-avg-1.onnx"
  "zipformer/decoder-epoch-99-avg-1.onnx|zipformer/decoder-epoch-99-avg-1.onnx"
  "zipformer/joiner-epoch-99-avg-1.onnx|zipformer/joiner-epoch-99-avg-1.onnx"
)

download_one() {
  local entry="$1"
  local rel="${entry%%|*}"
  local remote="${entry#*|}"
  local dst="${OUT_ROOT}/${rel}"
  local url="${BASE_URL}/${remote}"

  if [[ -s "${dst}" ]]; then
    echo "[skip] ${rel}"
    return 0
  fi

  mkdir -p "$(dirname "${dst}")"
  local tmp="${dst}.part"
  if curl -fsSL --retry 3 --retry-delay 2 -C - -o "${tmp}" "${url}"; then
    mv "${tmp}" "${dst}"
    local sz
    sz="$(du -h "${dst}" | awk '{print $1}')"
    echo "[ok]   ${rel} (${sz})"
  else
    echo "[FAIL] ${rel} (${url})" >&2
    return 1
  fi
}

export OUT_ROOT BASE_URL
export -f download_one

selected=()
for entry in "${MODELS[@]}"; do
  rel="${entry%%|*}"
  if [[ -z "${FILTER}" || "${rel}" == *"${FILTER}"* ]]; then
    selected+=("${entry}")
  fi
done

echo "[fetch_model_zoo] Downloading ${#selected[@]} ONNX model(s) into ${OUT_ROOT} ..."
printf '%s\n' "${selected[@]}" | xargs -P 6 -I {} bash -c 'download_one "$@"' _ {}
echo "[fetch_model_zoo] Done."
