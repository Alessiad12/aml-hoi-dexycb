# aml-hoi-dexycb

Estimating Poses of Hands Interacting with Objects Using Transformers (Advanced Machine Learning, A.Y. 2026/27 - Politecnico di Torino).

## Structure

- `dataset/`: DexYCB dataset loader, train/val/test split and data augmentation
- `models/`: HaMeR wrapper, multi-head HOI pose estimation network and extension
- `utils/`: evaluation metrics, losses and visualization utilities
- `data/`: local dataset and MANO files (ignored by git)
- `checkpoints/`: saved model weights (ignored by git)
- `train.py`: training script
- `eval.py`: evaluation script
