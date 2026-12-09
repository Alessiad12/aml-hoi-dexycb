import argparse
import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Train HOI model on DexYCB")
    parser.add_argument("--data_dir", type=str, default="data/dex-ycb")
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--wandb_project", type=str, default="aml-hoi-dexycb")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")


if __name__ == "__main__":
    main()
