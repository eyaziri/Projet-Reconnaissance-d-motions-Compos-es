import torch
import torch.nn as nn
import torchvision.models as models

class VisionOnlyModel(nn.Module):
    """Architecture pour le modèle Vision-Only - version simplifiée"""
    def __init__(self, num_classes=19):
        super().__init__()
        
        # Utiliser ResNet50 directement (sans encapsulation)
        self.model = models.resnet50(pretrained=False)
        
        # Modifier la dernière couche
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.model(x)

class SimpleVisionOnlyModel(nn.Module):
    """Version encore plus simple - juste un ResNet avec une couche FC modifiée"""
    def __init__(self, num_classes=19):
        super().__init__()
        
        # Charger ResNet50
        self.model = models.resnet50(pretrained=False)
        
        # Remplacer la couche fc originale par une nouvelle
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
    
    def forward(self, x):
        return self.model(x)

class VisionLLMModel(nn.Module):
    """Architecture pour le modèle Vision-LLM - version simplifiée"""
    def __init__(self, num_classes=19):
        super().__init__()
        
        # Vision encoder simple
        self.model = models.resnet50(pretrained=False)
        
        # Modifier la classification head
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.model(x)

# Fonction pour inspecter le state_dict
def inspect_state_dict(state_dict):
    """Affiche les clés du state_dict pour débogage"""
    print("=== INSPECTION DU STATE_DICT ===")
    print(f"Nombre de clés: {len(state_dict)}")
    print("\nPremières 10 clés:")
    for i, key in enumerate(list(state_dict.keys())[:10]):
        print(f"{i}: {key} - shape: {state_dict[key].shape}")
    
    print("\nDernières 10 clés:")
    for i, key in enumerate(list(state_dict.keys())[-10:]):
        print(f"{i}: {key} - shape: {state_dict[key].shape}")
    
    # Vérifier si c'est un modèle standard
    if "fc.weight" in state_dict or "classifier.weight" in state_dict:
        print("\nCe semble être un modèle standard (ResNet, etc.)")
    
    return list(state_dict.keys())

def get_model_architecture(model_type="vision_only", num_classes=19, state_dict=None):
    """Retourne l'architecture du modèle adaptée au state_dict"""
    
    if state_dict is not None:
        # Inspecter le state_dict pour déterminer l'architecture
        keys = list(state_dict.keys())
        
        # Vérifier le type de modèle basé sur les clés
        if any("resnet" in k.lower() or "layer" in k or "conv" in k for k in keys):
            # C'est probablement un ResNet
            if any("fc.1.weight" in k for k in keys):
                # Votre modèle avec architecture spécifique
                model = SimpleVisionOnlyModel(num_classes)
                print("Utilisation de SimpleVisionOnlyModel")
            else:
                # ResNet standard
                model = models.resnet50(pretrained=False)
                model.fc = nn.Linear(model.fc.in_features, num_classes)
                print("Utilisation de ResNet50 standard")
        else:
            # Essayer avec notre modèle custom
            if model_type == "vision_only":
                model = VisionOnlyModel(num_classes)
            else:
                model = VisionLLMModel(num_classes)
    
    else:
        # Sans state_dict, utiliser les modèles par défaut
        if model_type == "vision_only":
            model = SimpleVisionOnlyModel(num_classes)
        else:
            model = VisionLLMModel(num_classes)
    
    return model