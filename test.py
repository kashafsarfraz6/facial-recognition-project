
import torch
import json
import os

from model import SiameseNetwork

# Get project directory
project_path = os.path.dirname(os.path.abspath(__file__))

# Select available device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load model configuration
with open(project_path + "/model_config.json") as file:
    config = json.load(file)

# Initialize model
model = SiameseNetwork().to(device)

# Load trained weights
model.load_state_dict(
    torch.load(
        project_path + "/final_model.pth",
        map_location=device
    )
)

# Set evaluation mode
model.eval()

print("Model loaded successfully!")
print("Device:", device)
print("Embedding size:", config["embedding_size"])
print("Best validation AUC:", config["best_validation_auc"])
