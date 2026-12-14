"""
Préparation des données pour les modèles.

Ce fichier regroupe les fonctions qui lisent une fenêtre de 2 secondes
dans une vidéo et la mettent au format attendu par les modèles :
16 images carrées de 224 x 224 points.
"""

# 1. Bibliothèques
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# 2. Paramètres
NB_IMAGES = 16   # nombre d'images gardées par fenêtre
TAILLE = 224     # côté de l'image carrée attendue par les modèles


# 3. Mise au format d'une image
def redimensionner(image, taille=TAILLE):
    """Place l'image dans un carré sans la déformer, avec des bandes noires."""
    # Réduction de l'image : son plus grand côté devient égal à la taille voulue
    hauteur, largeur = image.shape[:2]
    echelle = taille / max(hauteur, largeur)
    nouvelle_largeur = round(largeur * echelle)
    nouvelle_hauteur = round(hauteur * echelle)
    image = cv2.resize(image, (nouvelle_largeur, nouvelle_hauteur))

    # Carré noir, dans lequel l'image réduite est placée au centre
    carre = np.zeros((taille, taille, 3), dtype=np.uint8)
    haut = (taille - nouvelle_hauteur) // 2
    gauche = (taille - nouvelle_largeur) // 2
    carre[haut:haut + nouvelle_hauteur, gauche:gauche + nouvelle_largeur] = image
    return carre


# 4. Lecture d'une fenêtre dans une vidéo
def lire_fenetre(chemin, debut, fin, nb_images=NB_IMAGES):
    """Renvoie nb_images images réparties entre debut et fin (en secondes)."""
    video = cv2.VideoCapture(chemin)
    fps = video.get(cv2.CAP_PROP_FPS)

    images = []
    for i in range(nb_images):
        # Instant de l'image numéro i, au milieu de sa tranche de temps
        seconde = debut + (i + 0.5) * (fin - debut) / nb_images
        video.set(cv2.CAP_PROP_POS_FRAMES, round(seconde * fps))
        ok, image = video.read()

        if ok:
            # Couleurs remises dans l'ordre rouge-vert-bleu, puis mise au format
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = redimensionner(image)
        else:
            # Image illisible : la précédente est reprise
            image = images[-1]
        images.append(image)

    video.release()
    return np.stack(images)

# 5. Chemin d'un clip à partir de son identifiant
def chemin_du_clip(clip_id, dossier_videos):
    """Transforme S1_Fall_01 en dossier/Subject 1/Fall/01.mp4."""
    sujet, classe, numero = clip_id.split("_")
    return f"{dossier_videos}/Subject {sujet[1:]}/{classe}/{numero}.mp4"


# 6. Jeu de fenêtres pour PyTorch
class FenetresVideo(Dataset):
    """Donne, pour chaque fenêtre, ses 16 images et son étiquette."""

    def __init__(self, fenetres, dossier_videos, augmentation=False):
        self.fenetres = fenetres.reset_index(drop=True)
        self.dossier_videos = dossier_videos
        self.augmentation = augmentation

    def __len__(self):
        return len(self.fenetres)

    def __getitem__(self, i):
        ligne = self.fenetres.iloc[i]
        chemin = chemin_du_clip(ligne["clip_id"], self.dossier_videos)
        images = lire_fenetre(chemin, ligne["debut"], ligne["fin"])
        if self.augmentation:
            images = augmenter(images)

        # Passage en tenseur, avec des valeurs entre 0 et 1
        tenseur = torch.from_numpy(images).float() / 255
        # Les couleurs sont placées avant la hauteur et la largeur, comme PyTorch l'attend
        tenseur = tenseur.permute(0, 3, 1, 2)
        return tenseur, int(ligne["etiquette"])

# 7. Augmentations, utilisées seulement pendant l'entraînement
def augmenter(images):
    """Modifie légèrement une fenêtre : retournement gauche-droite et luminosité."""
    # Retournement gauche-droite, une fois sur deux, identique pour les 16 images
    if np.random.rand() < 0.5:
        images = images[:, :, ::-1, :]

    # Luminosité multipliée par un facteur tiré entre 0,8 et 1,2
    facteur = np.random.uniform(0.8, 1.2)
    images = np.clip(images.astype(np.float32) * facteur, 0, 255).astype(np.uint8)
    return images

# 8. Préparation des fenêtres d'un clip, enregistrées dans des fichiers
def preparer_clip(chemin, fenetres_du_clip, dossier_sortie, nb_images=NB_IMAGES):
    """Lit le clip une seule fois et enregistre chacune de ses fenêtres dans un fichier."""
    # Lecture de toutes les images du clip, mises au format carré
    video = cv2.VideoCapture(chemin)
    fps = video.get(cv2.CAP_PROP_FPS)
    images_du_clip = []
    while True:
        ok, image = video.read()
        if not ok:
            break
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        images_du_clip.append(redimensionner(image))
    video.release()

    # Pour chaque fenêtre du clip : choix de ses 16 images, puis enregistrement
    for index, ligne in fenetres_du_clip.iterrows():
        images = []
        for i in range(nb_images):
            seconde = ligne["debut"] + (i + 0.5) * (ligne["fin"] - ligne["debut"]) / nb_images
            position = min(round(seconde * fps), len(images_du_clip) - 1)
            images.append(images_du_clip[position])
        nom = f"{dossier_sortie}/{ligne['clip_id']}_{int(ligne['numero']):03d}.npy"
        np.save(nom, np.stack(images))


# 9. Jeu de fenêtres déjà préparées
class FenetresPreparees(Dataset):
    """Relit les fenêtres enregistrées par preparer_clip."""

    def __init__(self, fenetres, dossier_fenetres, augmentation=False):
        self.fenetres = fenetres.reset_index(drop=True)
        self.dossier_fenetres = dossier_fenetres
        self.augmentation = augmentation

    def __len__(self):
        return len(self.fenetres)

    def __getitem__(self, i):
        ligne = self.fenetres.iloc[i]
        nom = f"{self.dossier_fenetres}/{ligne['clip_id']}_{int(ligne['numero']):03d}.npy"
        images = np.load(nom)

        if self.augmentation:
            images = augmenter(images)

        tenseur = torch.from_numpy(images).float() / 255
        tenseur = tenseur.permute(0, 3, 1, 2)
        return tenseur, int(ligne["etiquette"])