"""
Préparation des données pour les modèles.

Ce fichier regroupe les fonctions qui lisent une fenêtre de 2 secondes
dans une vidéo et la mettent au format attendu par les modèles :
16 images carrées de 224 x 224 points.
"""

# 1. Bibliothèques
import cv2
import numpy as np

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