# rknpu2c

An open-source offline ONNX-to-RKNN (`v1004`) compiler for Rockchip NPU.

Convert float or quantized ONNX models directly to `.rknn` without proprietary SDK required.

> **Supported hardware**: Rockchip RV1126B (verified on-board). More backends on the way!

---

## Comparison with official `rknn-toolkit2`

Same-board, same-precision (**INT8 vs INT8**) throughput benchmark on **RV1126B** (950 MHz NPU, 798 MHz DDR, **FPS**, higher is better):

| demo        | model_name            | inputs_shape     | dtype | RV1126B (`rknn-toolkit2`) | RV1126B (`rknpu2c`) | Speedup |
| ----------- | --------------------- | ---------------- | ----- | ------------------------- | ------------------- | ------- |
| mobilenet   | mobilenetv2-12        | [1, 3, 224, 224] | INT8  | 303.5                     | 261.3               | 0.86x   |
| yolov5      | yolov5s_relu          | [1, 3, 640, 640] | INT8  | 49.8                      | 45.8                | 0.92x   |
| yolov6      | yolov6n               | [1, 3, 640, 640] | INT8  | 91.4                      | **94.5**            | **1.03x** |
| yolov7      | yolov7-tiny           | [1, 3, 640, 640] | INT8  | 57.5                      | 53.7                | 0.93x   |
| yolov8      | yolov8n               | [1, 3, 640, 640] | INT8  | 70.7                      | **73.5**            | **1.04x** |
| yolov8_obb  | yolov8n-obb           | [1, 3, 640, 640] | INT8  | 71.8                      | **78.8**            | **1.10x** |
| yolov8_pose | yolov8n-pose          | [1, 3, 640, 640] | INT8  | 56.9                      | **64.5**            | **1.13x** |
| yolov8_seg  | yolov8s-seg           | [1, 3, 640, 640] | INT8  | 23.9                      | **24.0**            | **1.00x** |
| yolov10     | yolov10n              | [1, 3, 640, 640] | INT8  | 61.4                      | 60.2                | 0.98x   |
|             | yolov10s              | [1, 3, 640, 640] | INT8  | 29.0                      | 27.9                | 0.96x   |
| yolo11      | yolo11n               | [1, 3, 640, 640] | INT8  | 60.8                      | 59.5                | 0.98x   |
| yolox       | yolox_s               | [1, 3, 640, 640] | INT8  | 32.6                      | 31.6                | 0.97x   |
| yolo_world  | yolo_world_v2s        | [1, 3, 640, 640] | INT8  | 19.7                      | 18.9                | 0.96x   |
| ppseg       | pp_liteseg_cityscapes | [1, 3, 512, 512] | INT8  | 34.6                      | **54.9**            | **1.59x** |
| RetinaFace  | RetinaFace_mobile320  | [1, 3, 320, 320] | INT8  | 401.4                     | 333.5               | 0.83x   |
| PPOCR-Det   | ppocrv4_det           | [1, 3, 480, 480] | INT8  | 41.1                      | 39.8                | 0.97x   |

- Both `rknn-toolkit2` (`optimization_level=3`) and `rknpu2c` models were measured back-to-back on the exact same RV1126B board (950 MHz NPU, 798 MHz DDR, 20 iterations, 3 warmup) using `tools/npu-verify` (pure model inference time, excluding pre/post-processing).

### Additional INT8 / Mixed-Precision Benchmarks (RV1126B, 950 MHz)

Models where `rknn_model_zoo` publishes FP16-only baselines (listed separately since `rknpu2c` currently runs INT8 / FP16 mixed precision rather than full-graph FP16):

| demo             | model_name                  | inputs_shape            | dtype (`rknpu2c`) | RV1126B (`rknpu2c`) |
| ---------------- | --------------------------- | ----------------------- | ----------------- | ------------------- |
| LPRNet           | lprnet                      | [1, 3, 24, 94]          | INT8              | 1136.4 FPS          |
| mobilesam        | mobilesam_encoder_tiny      | [1, 3, 448, 448]        | INT8              | 6.6 FPS             |
| lite_transformer | lite-transformer-encoder-16 | embedding-256, token-16 | INT8              | 617.3 FPS           |
|                  | lite-transformer-decoder-16 | embedding-256, token-16 | INT8              | 245.1 FPS           |
| clip             | clip_images                 | [1, 3, 224, 224]        | INT8 / Hybrid15   | 30.0 / 18.2 FPS     |
| yamnet           | yamnet_3s                   | 3s audio                | INT8              | RTF 0.003           |
| whisper          | whisper_encoder_base_20s    | 20s audio (encoder)     | INT8              | RTF 0.023           |
---

## Quick Start

### Prerequisites

- Rust toolchain (`rustc` / `cargo`, edition 2021)
- Protocol Buffers compiler (`protoc`, required by `prost-build`)

### Build & Test

```bash
cargo build --release
cargo test --workspace
```

### Compile an ONNX Model

Basic INT8 compilation with image calibration and hardware `uint8` normalization (`CNA_CVT`):

```bash
./target/release/rknpu2c model.onnx model.rknn \
  --soc rv1126b \
  --cal calib_images/ \
  --mean 123.675,116.28,103.53 \
  --std 58.395,57.12,57.375
```

High-accuracy PTQ with MSE calibration, CLE + HBF + SmoothQuant, and FastBiasCorrection:

```bash
./target/release/rknpu2c det.onnx det.rknn \
  --input-shape 1,3,640,640 \
  --cal calib_list.txt \
  --cal-method mse \
  --equalize \
  --ibc \
  --mean 123.675,116.28,103.53 \
  --std 58.395,57.12,57.375
```

Transformer / ViT mixed-precision compilation (auto-promoting the top 15% most sensitive layers to FP16):

```bash
./target/release/rknpu2c clip_images.onnx clip_images.rknn \
  --cal clip_sample.npy \
  --precision hybrid \
  --hybrid-ratio 0.15
```

Run `./target/release/rknpu2c --help` to see all CLI options (including `--precision`, `--fp16-layers`, `--diag-quant`, `--rgb2bgr`, `--save-qdq`, and `--dump-ir`).

---

## License

This project is licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](./LICENSE).
