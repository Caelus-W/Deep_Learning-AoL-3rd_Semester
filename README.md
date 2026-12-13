# Leukemia ALL subtype classification (Deep Learning AoL)

Models: `custom_cnn`, `efficientnet_b0`, `resnet50`, `swin_t`  |  Framework: PyTorch (+ timm)

## Setup
    pip install -r requirements.txt
    # PyTorch with CUDA: choose the right command at https://pytorch.org/get-started/locally/

## 1. Build the manifest (once by one person, commit manifest.csv; paths are relative)
Cluster-based (grouped) split, the agreed approach: images are embedded with an ImageNet backbone,
clustered within each class, and whole clusters go to train/val/test.

    python make_group_manifest.py --data_root "path/to/Original" --out manifest.csv

(The older random-split version is still available: `python dataset.py --data_root "path/to/Original" --out manifest_random.csv`.)
Check the printed split sizes, class balance, and the leakage diagnostic. Use the per-class counts in the slides.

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

## 4. Error analysis and Grad-CAM (after evaluate.py, which now writes predictions.csv)
    python gradcam.py --model swin_t --split val --data_root "path/to/Original"
Look at gradcam_errors.png and gradcam_samples.png: does the heat sit on the cell or on the background /
bottom-right corner? `--all_stats` computes the corner_ratio for every image of the split.

## 5. Corner-occlusion test (does the model use the scale bar / marker?)
    python occlusion_corner.py --model resnet50 --split val --data_root "path/to/Original"
Compares predictions with the bottom-right corner hidden against three control corners.

## 6. Web Demo & Deployment (ResNet50 + Grad-CAM)
Install deployment dependencies (use CPU PyTorch wheels for lightweight inference):

    pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.3" torchvision
    pip install -r requirements-deploy.txt

Place the trained ResNet50 checkpoint at `runs/resnet50/best.pt` (or let the app auto-download & SHA-256 verify it on first run), then start the server:

    python -m app

Open http://localhost:7860 for the bilingual (EN/ID) web demo, or http://localhost:7860/docs for the FastAPI OpenAPI reference.
See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for Docker & Hugging Face Spaces instructions, and [docs/TESTING.md](docs/TESTING.md) for the 4-level test suite (`pytest -v`).


