#!/usr/bin/env bash
# Copyright FunASR (https://github.com/alibaba-damo-academy/FunASR). All Rights Reserved.
#  MIT License  (https://opensource.org/licenses/MIT)
#
# 使用本地模型 + 本地数据的 SeacoParaformer 微调脚本（单机，1..N 卡）。
# 由同目录 finetune.sh 改写：不依赖 ModelScope 在线下载，模型/数据/输出目录均可配置。
#
# 前置准备（在 GPU 机器的 FunASR 仓库根目录执行）：
#   1) 环境：
#        python3.12 -m venv .venv && source .venv/bin/activate
#        pip install torch torchaudio --index-url https://download.pytorch.org/whl/<cuda版本>
#        pip install -e .          # 本仓库源码（setup.py 不含 torch，需先装 torch）
#   2) 基座模型（本地目录，需含 model.pt config.yaml tokens.json am.mvn seg_dict 等）：
#        python - <<'PY'
#        import os
#        from modelscope import snapshot_download
#        snapshot_download(
#            "iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
#            local_dir=os.path.expanduser("~/seaco_ft/pretrained"),
#        )
#        PY
#      或 ModelScope 网页 / git clone 到 ~/seaco_ft/pretrained
#   3) 数据（16k 单声道 wav；建议与线上一致按 VAD 切成 1–15s 句子）：
#        train_wav.scp : 每行 "utt_id /abs/path/utt.wav"
#        train_text.txt: 每行 "utt_id 标注文本"（不带标点，数字/英文按 raw 文本口径标）
#        val_wav.scp / val_text.txt 同理（单独划分，不要与训练集重叠）
#        scp2jsonl ++scp_file_list='["train_wav.scp","train_text.txt"]' \
#          ++data_type_list='["source","target"]' ++jsonl_file_out="train.jsonl"
#        scp2jsonl ++scp_file_list='["val_wav.scp","val_text.txt"]' \
#          ++data_type_list='["source","target"]' ++jsonl_file_out="val.jsonl"
#
# 运行：
#   bash examples/industrial_data_pretraining/seaco_paraformer/finetune_local.sh
#
# 常用环境变量（都可省略，默认值见下）：
#   WORK_DIR=~/seaco_ft
#   MODEL_DIR=$WORK_DIR/pretrained
#   TRAIN_JSONL=$WORK_DIR/train.jsonl  VAL_JSONL=$WORK_DIR/val.jsonl
#   OUTPUT_DIR=$WORK_DIR/outputs
#   CUDA_VISIBLE_DEVICES=0              # 多卡用 0,1
#   BATCH_TYPE=example BATCH_SIZE=8     # 显存不够降到 4；也可 token 模式 BATCH_SIZE=2000
#   MAX_EPOCH=15 LR=0.0001
#   USE_FP16=false                      # 显存紧张可设 true
#   FREEZE_PARAM=""                     # 如 "encoder" 冻结编码器只训其余部分（可选）
#   RESUME=true                         # OUTPUT_DIR/model.pt 存在时自动续训
#
# 训练产物在 OUTPUT_DIR：model.pt.best / model.pt.ep{N} / model.pt.avg{N} / config.yaml。
# 之后取 model.pt.avg{N} 或 model.pt.best 导出 ONNX（见 funasr/models/seaco_paraformer/export_meta.py）。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"

WORK_DIR="${WORK_DIR:-$HOME/seaco_ft}"
MODEL_DIR="${MODEL_DIR:-$WORK_DIR/pretrained}"
TRAIN_JSONL="${TRAIN_JSONL:-$WORK_DIR/train.jsonl}"
VAL_JSONL="${VAL_JSONL:-$WORK_DIR/val.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$WORK_DIR/outputs}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
BATCH_TYPE="${BATCH_TYPE:-example}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_EPOCH="${MAX_EPOCH:-15}"
LR="${LR:-0.0001}"
LOG_INTERVAL="${LOG_INTERVAL:-10}"
VALIDATE_INTERVAL="${VALIDATE_INTERVAL:-200}"
SAVE_CHECKPOINT_INTERVAL="${SAVE_CHECKPOINT_INTERVAL:-200}"
KEEP_NBEST_MODELS="${KEEP_NBEST_MODELS:-10}"
AVG_NBEST_MODEL="${AVG_NBEST_MODEL:-5}"
NUM_WORKERS="${NUM_WORKERS:-4}"
USE_FP16="${USE_FP16:-false}"
FREEZE_PARAM="${FREEZE_PARAM:-}"
RESUME="${RESUME:-true}"
MASTER_PORT="${MASTER_PORT:-26669}"

# ---- 基本检查 ----
if ! command -v torchrun >/dev/null 2>&1; then
  echo "错误: 找不到 torchrun，请先在虚拟环境中安装 PyTorch (pip install torch torchaudio ...)." >&2
  exit 1
fi
if [ ! -f "${MODEL_DIR}/model.pt" ] || [ ! -f "${MODEL_DIR}/config.yaml" ]; then
  echo "错误: 基座模型目录不完整: ${MODEL_DIR} (需要 model.pt 和 config.yaml)" >&2
  echo "请先下载 iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch 到该目录," >&2
  echo "或用 MODEL_DIR=/path/to/pretrained 指定已有目录。" >&2
  exit 1
fi
if [ ! -f "${TRAIN_JSONL}" ]; then
  echo "错误: 训练数据不存在: ${TRAIN_JSONL}" >&2
  echo "请先用 scp2jsonl 从 wav.scp + text.txt 生成 jsonl（格式见脚本头部注释）。" >&2
  exit 1
fi
if [ ! -f "${VAL_JSONL}" ]; then
  echo "错误: 验证数据不存在: ${VAL_JSONL}" >&2
  echo "请先准备单独的验证集并使用 scp2jsonl 生成 val.jsonl。" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES
gpu_num=$(echo "${CUDA_VISIBLE_DEVICES}" | awk -F',' '{print NF}')

# 确保 import funasr 解析到当前仓库源码（未 pip install -e . 时也能跑）
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

mkdir -p "${OUTPUT_DIR}"
LOG_FILE="${OUTPUT_DIR}/log.txt"

DISTRIBUTED_ARGS=(
  --nnodes "${WORLD_SIZE:-1}"
  --nproc_per_node "${gpu_num}"
  --node_rank "${RANK:-0}"
  --master_addr "${MASTER_ADDR:-127.0.0.1}"
  --master_port "${MASTER_PORT}"
)

EXTRA_ARGS=(++train_conf.use_fp16="${USE_FP16}")
if [ -n "${FREEZE_PARAM}" ]; then
  EXTRA_ARGS+=(++freeze_param="${FREEZE_PARAM}")
fi

echo "仓库: ${REPO_ROOT}"
echo "基座模型: ${MODEL_DIR}"
echo "训练数据: ${TRAIN_JSONL}"
echo "验证数据: ${VAL_JSONL}"
echo "输出目录: ${OUTPUT_DIR}"
echo "日志: ${LOG_FILE}"
echo "GPU: ${CUDA_VISIBLE_DEVICES} (gpu_num=${gpu_num}), batch_type=${BATCH_TYPE}, batch_size=${BATCH_SIZE}, max_epoch=${MAX_EPOCH}, lr=${LR}"

cd "${REPO_ROOT}"
torchrun "${DISTRIBUTED_ARGS[@]}" \
  "${REPO_ROOT}/funasr/bin/train_ds.py" \
  ++model="${MODEL_DIR}" \
  ++train_data_set_list="${TRAIN_JSONL}" \
  ++valid_data_set_list="${VAL_JSONL}" \
  ++dataset="AudioDatasetHotword" \
  ++dataset_conf.index_ds="IndexDSJsonl" \
  ++dataset_conf.data_split_num=1 \
  ++dataset_conf.batch_sampler="BatchSampler" \
  ++dataset_conf.batch_size="${BATCH_SIZE}" \
  ++dataset_conf.sort_size=1024 \
  ++dataset_conf.batch_type="${BATCH_TYPE}" \
  ++dataset_conf.num_workers="${NUM_WORKERS}" \
  ++train_conf.max_epoch="${MAX_EPOCH}" \
  ++train_conf.log_interval="${LOG_INTERVAL}" \
  ++train_conf.resume="${RESUME}" \
  ++train_conf.validate_interval="${VALIDATE_INTERVAL}" \
  ++train_conf.save_checkpoint_interval="${SAVE_CHECKPOINT_INTERVAL}" \
  ++train_conf.avg_keep_nbest_models_type='loss' \
  ++train_conf.keep_nbest_models="${KEEP_NBEST_MODELS}" \
  ++train_conf.avg_nbest_model="${AVG_NBEST_MODEL}" \
  ++train_conf.use_deepspeed=false \
  ++train_conf.find_unused_parameters=true \
  ++optim_conf.lr="${LR}" \
  ++output_dir="${OUTPUT_DIR}" \
  "${EXTRA_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
