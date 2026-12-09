import argparse
import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate HOI model on DexYCB")
    parser.add_argument("--data_dir", type=str, default="data/dex-ycb")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")


if __name__ == "__main__":
    main()
