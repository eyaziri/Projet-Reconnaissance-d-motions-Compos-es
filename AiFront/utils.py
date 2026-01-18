import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
import torchvision.transforms as transforms
import io
import os
import torchvision.models as models
import torch.nn as nn

class ImageProcessor:
    """Classe pour le prétraitement des images"""
    
    def __init__(self, img_size=224):
        self.img_size = img_size
        
        # Transformation standard (comme ImageNet)
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def load_and_preprocess(self, image_input):
        """Charge et prétraite une image - supporte UploadedFile et PIL.Image"""
        try:
            # Si c'est un UploadedFile de Streamlit
            if hasattr(image_input, 'read'):
                # Lire l'image depuis l'UploadedFile
                image_bytes = image_input.read()
                image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            # Si c'est un chemin de fichier
            elif isinstance(image_input, str):
                image = Image.open(image_input).convert('RGB')
            # Si c'est déjà une PIL Image
            elif isinstance(image_input, Image.Image):
                image = image_input.convert('RGB')
            else:
                raise ValueError(f"Type d'image non supporté: {type(image_input)}")
            
            # Détection du visage (optionnel)
            image = self.detect_and_crop_face(image)
            
            # Appliquer la transformation
            input_tensor = self.transform(image)
            return input_tensor.unsqueeze(0), image
            
        except Exception as e:
            print(f"Erreur lors du prétraitement: {e}")
            # Retourner une image par défaut en cas d'erreur
            default_image = Image.new('RGB', (self.img_size, self.img_size), color='gray')
            input_tensor = self.transform(default_image)
            return input_tensor.unsqueeze(0), default_image
    
    def detect_and_crop_face(self, image):
        """Détecte et recadre le visage"""
        try:
            img_np = np.array(image)
            
            # Convertir en niveaux de gris
            if len(img_np.shape) == 3:
                gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
            else:
                gray = img_np
            
            # Détecteur de visage
            try:
                face_cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                )
            except:
                # Alternative si le chemin n'est pas trouvé
                face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
            
            faces = face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5,
                minSize=(30, 30)
            )
            
            if len(faces) > 0:
                # Prendre le visage le plus grand
                x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
                
                # Ajouter une marge de 25%
                margin_w = int(w * 0.25)
                margin_h = int(h * 0.25)
                x = max(0, x - margin_w)
                y = max(0, y - margin_h)
                w = min(img_np.shape[1] - x, w + 2 * margin_w)
                h = min(img_np.shape[0] - y, h + 2 * margin_h)
                
                face_img = img_np[y:y+h, x:x+w]
                return Image.fromarray(face_img)
                
        except Exception as e:
            print(f"Erreur détection visage: {e}")
        
        return image

class ModelManager:
    """Gère le chargement et l'utilisation des modèles"""
    
    def __init__(self, device):
        self.device = device
        self.image_processor = ImageProcessor()
    
    def create_model_architecture(self, num_classes=19):
        """Crée une architecture de modèle simple compatible avec ResNet"""
        # Architecture simple basée sur ResNet
        model = models.resnet50(pretrained=False)
        
        # Modifier la dernière couche
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, num_classes)
        
        return model
    
    def load_model_smart(self, model_path, model_type="vision_only", num_classes=19):
        """Charge intelligemment le modèle en analysant le state_dict"""
        try:
            print(f"\n=== CHARGEMENT DU MODÈLE {model_type.upper()} ===")
            
            # Vérifier si le fichier existe
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Fichier non trouvé: {model_path}")
            
            # Charger le checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Créer le modèle
            model = self.create_model_architecture(num_classes)
            
            # Vérifier ce que contient le checkpoint
            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
            else:
                # C'est le modèle complet
                model = checkpoint
                model.eval()
                model.to(self.device)
                return model, {}
            
            # Nettoyer les clés (supprimer 'module.' si présent)
            cleaned_state_dict = {}
            for key, value in state_dict.items():
                if key.startswith('module.'):
                    new_key = key[7:]
                else:
                    new_key = key
                cleaned_state_dict[new_key] = value
            
            # Charger le state_dict avec strict=False pour plus de flexibilité
            model.load_state_dict(cleaned_state_dict, strict=False)
            
            # Mettre en mode évaluation
            model.eval()
            model.to(self.device)
            
            print(f"✅ Modèle {model_type} chargé avec succès sur {self.device}")
            
            return model, {}
            
        except Exception as e:
            raise Exception(f"Erreur lors du chargement du modèle: {str(e)}")
    
    def predict(self, model, image_tensor):
        """Faire une prédiction avec le modèle"""
        with torch.no_grad():
            image_tensor = image_tensor.to(self.device)
            output = model(image_tensor)
            
            # Softmax pour obtenir les probabilités
            probabilities = F.softmax(output, dim=1)
            
            # Obtenir la prédiction
            confidence, pred_idx = torch.max(probabilities, 1)
            
            # Top 5 prédictions
            top5_conf, top5_idx = torch.topk(probabilities, 5)
            
            return {
                'prediction': pred_idx.item(),
                'confidence': confidence.item(),
                'probabilities': probabilities.cpu().numpy()[0],
                'raw_output': output.cpu().numpy()[0],
                'top5_indices': top5_idx.cpu().numpy()[0],
                'top5_confidences': top5_conf.cpu().numpy()[0]
            }
    
    def get_top_predictions(self, probabilities, classes, top_k=5):
        """Retourne les top k prédictions"""
        top_indices = np.argsort(probabilities)[-top_k:][::-1]
        return [(classes[i], float(probabilities[i])) for i in top_indices]

# Fonctions utilitaires pour les descriptions
def get_emotion_description(emotion):
    """Retourne la description d'une émotion"""
    descriptions = {
        "Neutral": "Expression faciale neutre, sans émotion particulière visible.",
        "Happy": "Visage joyeux avec sourire, coins des lèvres relevés, yeux pétillants.",
        "Sad": "Expression triste, sourcils rapprochés et relevés au centre, commissures des lèvres vers le bas.",
        "Surprised": "Surprise visible, sourcils arqués, yeux grands ouverts, bouche en 'O'.",
        "Fearful": "Peur manifeste, sourcils relevés et rapprochés, yeux écarquillés, bouche tendue.",
        "Disgusted": "Dégoût apparent, nez plissé, lèvre supérieure relevée, sourcils abaissés.",
        "Angry": "Colère visible, sourcils froncés et abaissés, yeux fixes, bouche serrée.",
        "Happily Surprised": "Combinaison de joie et surprise - sourire large avec yeux écarquillés.",
        "Happily Disgusted": "Mélange complexe de joie et dégoût - sourire avec éléments de dégoût.",
        "Sadly Fearful": "Tristesse teintée de peur - expression mélancolique avec yeux inquiets.",
        "Sadly Angry": "Colère mélangée à de la tristesse - froncement de sourcils avec regard triste.",
        "Sadly Surprised": "Surprise avec une nuance de tristesse - yeux grands ouverts mais regards tristes.",
        "Fearfully Angry": "Peur combinée à de la colère - expression intense et nerveuse.",
        "Fearfully Surprised": "Surprise mêlée de peur - étonnement avec une composante anxieuse.",
        "Disgustedly Surprised": "Surprise avec expression de dégoût - étonnement dégoûté.",
        "Disgustedly Angry": "Dégoût mélangé à de la colère - répulsion avec agacement.",
        "Appalled": "Horreur ou dégoût intense - réaction de rejet profonde.",
        "Hatred": "Haine profonde, expression intense et concentrée.",
        "Awed": "Stupéfaction ou admiration mêlée de crainte - émerveillement respectueux."
    }
    return descriptions.get(emotion, "Expression faciale complexe détectée.")