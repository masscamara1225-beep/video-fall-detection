"""
Entraînement et prédiction.

Ce fichier contient les fonctions qui entraînent un modèle sur des lots
de fenêtres, puis qui calculent ses probabilités de chute.
"""

# 1. Bibliothèques
import torch


# 2. Choix de la machine de calcul
def choisir_machine():
    """Utilise une carte de calcul si elle existe, sinon le processeur."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# 3. Une époque d'entraînement
def entrainer_une_epoque(modele, lots, optimiseur, fonction_perte, machine):
    """Fait voir toutes les fenêtres au modèle une fois, et renvoie la perte moyenne."""
    modele.train()
    perte_totale = 0.0
    nb_fenetres = 0

    for videos, etiquettes in lots:
        videos = videos.to(machine)
        etiquettes = etiquettes.float().to(machine)

        optimiseur.zero_grad()
        scores = modele(videos)                      # le modèle répond
        perte = fonction_perte(scores, etiquettes)   # mesure de l'erreur
        perte.backward()                             # calcul des corrections
        optimiseur.step()                            # application des corrections

        perte_totale = perte_totale + perte.item() * len(etiquettes)
        nb_fenetres = nb_fenetres + len(etiquettes)

    return perte_totale / nb_fenetres


# 4. Prédiction
def predire(modele, lots, machine):
    """Renvoie la probabilité de chute de chaque fenêtre, sans modifier le modèle."""
    modele.eval()
    probabilites = []

    with torch.no_grad():
        for videos, etiquettes in lots:
            scores = modele(videos.to(machine))
            probabilites.extend(torch.sigmoid(scores).cpu().tolist())

    return probabilites