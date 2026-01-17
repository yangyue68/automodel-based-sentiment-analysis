from pathlib import Path

import torch

ROOT_DIR = Path(__file__).parent.parent
PROCESSED_DIR = ROOT_DIR / "data"/"processed"
RAW_DIR = ROOT_DIR / "data"/"raw"
LOGS_DIR = ROOT_DIR / "logs"
MODELS_DIR = ROOT_DIR / "models"
PRETRAINED_DIR = ROOT_DIR / "pretrained_models"

SEQ_LEN=128
BATCH_SIZE=64
NUM_WORKERS=4
LEARNING_RATE=1e-6#参数变多了，学习率要小一点
EPOCH=15
# EMBEDDING_DIM=128
# HIDDEN_DIM=256

DEVICE="cuda" if torch.cuda.is_available() else "cpu"