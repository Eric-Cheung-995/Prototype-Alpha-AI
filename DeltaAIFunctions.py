import torch
from ai_model import SimpleAI
from torchvision import transforms
from PIL import Image

class DeltaAIFunctions:
    def __init__(self, model_class=SimpleAI, device=None):
        self.model_class = model_class
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ----------------------
    # Save model
    # ----------------------
    def save(self, model, path):
        """Save model weights to a file."""
        torch.save(model.state_dict(), path)
        print(f"Model saved to {path}")
    
    # ----------------------
    # Load model
    # ----------------------
    def load(self, model, path, training=False):
        """
        Load model weights into an existing model.
        """
        model.load_state_dict(torch.load(path, map_location=self.device))
        
        model = model.to(self.device)
    
        if training:
            model.train()
        else:
            model.eval()
    
        print(f"Model loaded from {path} (training={training})")
        return model

  