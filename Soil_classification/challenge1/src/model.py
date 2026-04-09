# src/model.py

import torch
import torch.nn as nn
import torchvision.models as models

def get_model(num_classes=4):
    # Use weights=None to avoid network downloads at runtime.
    # The trained checkpoint in `models/*.pth` contains the full model weights.
    model = models.resnet18(weights=None)
    
    # Unfreeze all layers (full fine-tuning)
    for param in model.parameters():
        param.requires_grad = True

    # Replace the final classification layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model
