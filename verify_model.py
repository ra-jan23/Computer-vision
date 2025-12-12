
import torch
from model import SimpleCNN

def verify_model():
    print("Initializing model...")
    model = SimpleCNN()
    
    # Check GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, 32, 32).to(device)
    
    print("Running forward pass with dummy input...")
    try:
        output = model(dummy_input)
        print(f"Output shape: {output.shape}")
        
        expected_shape = (1, 10)
        if output.shape == expected_shape:
            print("SUCCESS: Model output shape matches expected (Batch Size, Classes).")
        else:
            print(f"FAILURE: Expected shape {expected_shape}, got {output.shape}")
            
    except Exception as e:
        print(f"FAILURE: Error during forward pass: {e}")

if __name__ == "__main__":
    verify_model()
