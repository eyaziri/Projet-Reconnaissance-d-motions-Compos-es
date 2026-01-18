import torch

# Chemins des modèles
VISION_ONLY_MODEL_PATH = "models/visionOnly.pth"
VISION_LLM_MODEL_PATH = "models/visionOnly.pth"

# Classes d'émotions RAF-CE
EMOTION_CLASSES = [
    "Neutral",
    "Happy",
    "Sad",
    "Surprised",
    "Fearful",
    "Disgusted",
    "Angry",
    "Happily Surprised",
    "Happily Disgusted",
    "Sadly Fearful",
    "Sadly Angry",
    "Sadly Surprised",
    "Fearfully Angry",
    "Fearfully Surprised",
    "Disgustedly Surprised",
    "Disgustedly Angry",
    "Appalled",
    "Hatred",
    "Awed"
]

# Configuration
IMAGE_SIZE = 224
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Types de modèles
VISION_ONLY_TYPE = "vision_only"
VISION_LLM_TYPE = "vision_llm"

# Paramètres d'affichage
TOP_K_PREDICTIONS = 5
CONFIDENCE_THRESHOLD = 0.1