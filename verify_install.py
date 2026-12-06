
try:
    import torch
    print(f"Torch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    
    import torchvision
    print(f"Torchvision Version: {torchvision.__version__}")
    
    print("SUCCESS: PyTorch loaded successfully without DLL errors.")
except ImportError as e:
    print(f"FAIL: Import Error: {e}")
except OSError as e:
    print(f"FAIL: OS Error (DLL missing?): {e}")
except Exception as e:
    print(f"FAIL: Unexpected Error: {e}")
