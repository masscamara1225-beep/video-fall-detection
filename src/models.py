"""
Modèles de détection de chutes.

Ce fichier contient les modèles comparés dans le projet.
Chacun reçoit un lot de fenêtres de 16 images et renvoie un score de chute par fenêtre.
"""

# 1. Bibliothèques
import torch
import torch.nn as nn
from torchvision import models
from transformers import VideoMAEForVideoClassification


# 2. Modèle M1 : CNN + LSTM
class CnnLstm(nn.Module):
    """ResNet-18 appliqué à chaque image, puis LSTM sur la suite des 16 résumés."""

    def __init__(self, taille_memoire=128):
        super().__init__()
        # CNN déjà entraîné sur ImageNet, dont on retire la dernière couche
        resnet = models.resnet18(weights="IMAGENET1K_V1")
        resnet.fc = nn.Identity()
        self.cnn = resnet

        # Moyenne et écart des couleurs attendus par ce CNN
        self.register_buffer("moyenne", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("ecart", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # LSTM qui lit les 16 résumés de 512 nombres
        self.lstm = nn.LSTM(input_size=512, hidden_size=taille_memoire, batch_first=True)

        # Couche finale : un seul nombre, le score de chute
        self.sortie = nn.Linear(taille_memoire, 1)

    def forward(self, videos):
        # videos : un lot de fenêtres, de forme (lot, 16, 3, 224, 224)
        lot, nb_images, couleurs, hauteur, largeur = videos.shape

        # Toutes les images du lot sont mises à la suite et passent dans le CNN
        images = videos.reshape(lot * nb_images, couleurs, hauteur, largeur)
        images = (images - self.moyenne) / self.ecart
        resumes = self.cnn(images)

        # Les résumés sont regroupés par fenêtre : 16 résumés de 512 nombres
        resumes = resumes.reshape(lot, nb_images, 512)

        # Le LSTM lit la suite ; on garde ce qu'il a retenu après la dernière image
        suite, (memoire, cellule) = self.lstm(resumes)
        score = self.sortie(memoire[-1])
        return score.squeeze(1)
    
# 3. Modèle M2 : VideoMAE
class VideoMae(nn.Module):
    def __init__(self, nom="MCG-NJU/videomae-base-finetuned-kinetics"):
        super().__init__()
        self.transformer = VideoMAEForVideoClassification.from_pretrained(
            nom, num_labels=1, ignore_mismatched_sizes=True
        )
        self.register_buffer("moyenne", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1))
        self.register_buffer("ecart", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1))

    def forward(self, videos):
        videos = (videos - self.moyenne) / self.ecart
        score = self.transformer(pixel_values=videos).logits
        return score.squeeze(1)