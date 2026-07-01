"""Check whether PyTorch can use the laptop GPU."""

from __future__ import annotations


def main() -> None:
    try:
        import torch
    except ImportError:
        print("PyTorch is not installed in this Python environment.")
        print("Install dependencies first, then install a CUDA-enabled PyTorch build if you have an NVIDIA GPU.")
        return

    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        current = torch.cuda.current_device()
        print("CUDA is available.")
        print(f"GPU count: {device_count}")
        print(f"Active GPU: {torch.cuda.get_device_name(current)}")
        print(f"PyTorch CUDA version: {torch.version.cuda}")
        return

    print("CUDA is not available to PyTorch.")
    print(f"PyTorch version: {torch.__version__}")
    print("Training will fall back to CPU unless a CUDA-enabled PyTorch build and NVIDIA driver are installed.")


if __name__ == "__main__":
    main()

