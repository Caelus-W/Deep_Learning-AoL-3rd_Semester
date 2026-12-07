# Leukemia ALL subtype classification (Deep Learning AoL)

Models: `custom_cnn`, `efficientnet_b0`, `resnet50`, `swin_t`  |  Framework: PyTorch (+ timm)

## Setup
    pip install -r requirements.txt
    # PyTorch with CUDA: choose the right command at https://pytorch.org/get-started/locally/

## 1. Build the manifest (once by one person, commit manifest.csv; paths are relative)
    python dataset.py --data_root "path/to/Original" --out manifest.csv
Check the printed folder -> label mapping and the per-class counts. Use these counts in the slides.

## 2. Train (one model at a time)
    python train.py --model custom_cnn      --epochs 40 --data_root "path/to/Original"
    python train.py --model efficientnet_b0 --epochs 30 --data_root "path/to/Original"
    python train.py --model resnet50        --epochs 30 --batch_size 24 --data_root "path/to/Original"
    python train.py --model swin_t          --epochs 30 --batch_size 24 --data_root "path/to/Original"
If you hit out-of-memory, lower `--batch_size` (check usage with `nvidia-smi`).
On Windows keep `--num_workers 0` first; try 2-4 once the script runs.

## 3. Evaluate
    python evaluate.py --model swin_t --split val  --data_root "path/to/Original"   # while developing
    python evaluate.py --model swin_t --split test --data_root "path/to/Original"  # FINAL TEST: once per model

Never tune hyper-parameters on the test split; it is only for the Final Test slide.
