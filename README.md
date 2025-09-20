# DeepConvSSM Codebase

This repository implements the Deep Convolutional State Space Model  and serves as a comprehensive deep learning framework for Human Activity Recognition (HAR).

## Features
- Unified model interface: switch via `--model` (e.g., `DeepConvSSM`, `DynamicWHAR`, `FC_STGNN`, `PatchTST`, `TimeMIL`, `Medformer`, `UniMTS_STGCN`).
- Dataset presets: `--dataset` automatically injects window size, number of classes, node settings, etc. (see `configs.py`).
- End-to-end pipeline: training/validation, ACC/macro-F1 metrics, confusion matrix saving, CSV export, logging, and model saving.

## Environment
- Python 3.8+
- PyTorch (CUDA environment recommended)
- Other deps: numpy, pandas, scikit-learn, einops, timm

Installation example:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install numpy pandas scikit-learn einops timm
```

## Quick Start
Example commands (using `main.py`):
```bash
# DeepConvSSM + skoda dataset
python main.py --model DeepConvSSM --dataset skoda_right_196_98 --gpu 0 --times 1

# Other models
python main.py --model PatchTST      --dataset opp_24_12        --gpu 0
python main.py --model Medformer     --dataset realdisp_100_50  --gpu 0
python main.py --model FC_STGNN      --dataset skoda_right_196_98 --gpu 0
python main.py --model UniMTS_STGCN  --dataset opp_60_30        --gpu 0

# DynamicWHAR experiments (see scripts/exp.md for more examples)
python main.py --model DynamicWHAR --dataset opp_24_12 --Scheduling_lambda 0.995 --times 3
python main.py --model DynamicWHAR --dataset opp_60_30 --Scheduling_lambda 0.995 --times 3
```
Outputs:
- Logs & weights: `save/{dataset}/{model}/{mode}/{user}/`
- Final confusion matrix: `FinalConMat.npy`
- Aggregated metrics CSV: `runs/user_acc_f1_scores.csv`

## Common Arguments (see `configs.py` for full list)
- Basic: `--model`, `--dataset`, `--gpu`, `--times`, `--epochs`, `--batch_size`, `--model_path`
- TimeMIL: `--timemil_mDim --timemil_dropout --timemil_num_heads --timemil_inception_channels`
- Medformer: `--medformer_d_model --medformer_n_heads --medformer_e_layers --medformer_d_ff --medformer_dropout --medformer_patch_len_list --medformer_augmentations --medformer_activation`


## Available Models (from `models/__init__.py`)
- `DeepConvSSM`
- `DynamicWHAR`
- `FC_STGNN`
- `HAR_MAMBA`
- `Medformer`
- `PatchTST`
- `TimeMIL`
- `UniMTS_STGCN`, `UniMTS_STGCN_Pretrained`

Some models may rely on additional third-party implementations. Missing optional dependencies are guarded by try/except in exports to avoid import-time failures.


## Project Structure
```
.
├─ configs.py           # Arg parsing & dataset presets
├─ main.py              # Training / evaluation entry
├─ data.py              # Data loading (load_data)
├─ logger.py            # Logging & metric recorder
├─ utils.py             # Utility functions (data preprocessing, edge init)
├─ scripts/
│  └─ exp.md            # Experiment commands & examples
├─ Dataset/
│  └─ README.md         # Dataset download links
├─ MAMBA/               # Mamba implementation modules
├─ layers/              # 通用神经网络层组件
│  ├─ __init__.py       # 层组件导出接口
│  └─ medformer_layers.py  # Medformer相关层实现
├─ models/
│  ├─ __init__.py       # Unified model exports
│  ├─ DeepConvSSM.py
│  ├─ DynamicWHAR.py
│  ├─ FC_STGNN.py
│  ├─ HARmamba.py
│  ├─ Medformer.py
│  ├─ PatchTST.py
│  ├─ TimeMIL.py
│  └─ UniMTS_STGCN.py
└─ runs/                # Metrics CSV (generated after runs)
```

## License & Citation
- If this project is helpful for your research or applications, please consider citing this repository.
