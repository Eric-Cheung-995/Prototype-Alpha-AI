import torch
from ai_model import SimpleAI

model = SimpleAI()
model.load_state_dict(torch.load("ai_model.pth"))

model.eval()

print("Model loaded!")