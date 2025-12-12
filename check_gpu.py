
import torch
import sys

def check_gpu():
    print(f"PyTorch Version: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"CUDA is available!")
        print(f"Device Name: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
        return True
    else:
        print("CUDA is NOT available. Using CPU.")
        return False

if __name__ == "__main__":
    success = check_gpu()
    if not success:
        sys.exit(1)
