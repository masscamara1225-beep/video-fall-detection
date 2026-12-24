"""
Calcul des scores à partir d'un tableau de prédictions.

Le tableau contient une ligne par fenêtre, avec son étiquette
(1 chute, 0 normal, -1 ignorée) et la probabilité donnée par le modèle.
"""

# 1. Bibliothèques
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score


# 2. Scores au niveau des fenêtres
def scores_fenetres(predictions, seuil=0.5):
    """Sensibilité, spécificité, F1 et AUC, sans les fenêtres ignorées."""
    utiles = predictions[predictions["etiquette"] != -1]
    alerte = utiles["probabilite"] >= seuil
    chute = utiles["etiquette"] == 1

    chutes_detectees = (chute & alerte).sum()
    chutes_ratees = (chute & ~alerte).sum()
    fausses_alertes = (~chute & alerte).sum()
    normales_reconnues = (~chute & ~alerte).sum()

    return {
        "sensibilite": chutes_detectees / (chutes_detectees + chutes_ratees),
        "specificite": normales_reconnues / (normales_reconnues + fausses_alertes),
        "f1": 2 * chutes_detectees / (2 * chutes_detectees + fausses_alertes + chutes_ratees),
        "auc": roc_auc_score(utiles["etiquette"], utiles["probabilite"]),
    }

# 3. Jugement par clip
def plus_longue_suite(alertes):
    """Nombre maximal d'alertes qui se suivent dans un clip."""
    plus_longue = 0
    en_cours = 0
    for alerte in alertes:
        en_cours = en_cours + 1 if alerte else 0
        plus_longue = max(plus_longue, en_cours)
    return plus_longue


def jugement_par_clip(predictions, seuil=0.5, nb_consecutives=1):
    """Un clip est déclaré « chute » si assez de fenêtres de suite dépassent le seuil."""
    lignes = []
    for clip_id, fenetres in predictions.groupby("clip_id"):
        fenetres = fenetres.sort_values("numero")
        alertes = (fenetres["probabilite"] >= seuil).tolist()
        lignes.append({
            "clip_id": clip_id,
            "classe": fenetres["classe"].iloc[0],
            "alerte": plus_longue_suite(alertes) >= nb_consecutives,
        })
    return pd.DataFrame(lignes)


# 4. Scores au niveau des clips
def scores_clips(predictions, seuil=0.5, nb_consecutives=1):
    """Part des chutes détectées et part des activités normales reconnues."""
    clips = jugement_par_clip(predictions, seuil, nb_consecutives)
    chute = clips["classe"] == "Fall"
    alerte = clips["alerte"]
    return {
        "chutes_detectees": int((chute & alerte).sum()),
        "nb_chutes": int(chute.sum()),
        "normales_reconnues": int((~chute & ~alerte).sum()),
        "nb_normales": int((~chute).sum()),
    }

# 5. Début de chute et durée de chaque clip, lus dans le catalogue
def infos_clips(chemin_catalogue):
    catalogue = pd.read_csv(chemin_catalogue)
    catalogue["clip_id"] = (
        "S" + catalogue["sujet"].astype(str)
        + "_" + catalogue["classe"]
        + "_" + catalogue["File Name"].str[:2]
    )
    return catalogue[["clip_id", "debut_chute", "duree"]]


# 6. Délai de détection des chutes
def delais_detection(predictions, clips, seuil=0.5):
    """Temps entre le début de la chute et la fin de la première fenêtre qui sonne."""
    chutes = predictions[predictions["classe"] == "Fall"].merge(clips, on="clip_id")
    lignes = []
    for clip_id, fenetres in chutes.groupby("clip_id"):
        debut_chute = fenetres["debut_chute"].iloc[0]
        apres = fenetres[(fenetres["probabilite"] >= seuil) & (fenetres["fin"] > debut_chute)]
        delai = apres["fin"].min() - debut_chute if len(apres) > 0 else np.nan
        lignes.append({"clip_id": clip_id, "delai": delai})
    return pd.DataFrame(lignes)


# 7. Fausses alertes par minute sur les vidéos normales
def fausses_alertes_par_minute(predictions, clips, seuil=0.5):
    """Une suite de fenêtres qui sonnent compte pour une seule alerte."""
    normales = predictions[predictions["classe"] == "ADL"].merge(clips, on="clip_id")
    nb_alertes = 0
    duree_totale = 0
    for clip_id, fenetres in normales.groupby("clip_id"):
        fenetres = fenetres.sort_values("numero")
        alertes = (fenetres["probabilite"] >= seuil).tolist()
        for i in range(len(alertes)):
            if alertes[i] and (i == 0 or not alertes[i - 1]):
                nb_alertes += 1
        duree_totale += fenetres["duree"].iloc[0]
    return nb_alertes / (duree_totale / 60)

# 8. Tableau des scores de tous les entraînements d'un modèle
def tableau_des_scores(predictions, clips):
    """Une ligne par entraînement (un pli, une graine)."""
    lignes = []
    for (pli, graine), un in predictions.groupby(["pli", "graine"]):
        fenetres = scores_fenetres(un)
        par_clip = scores_clips(un)
        lignes.append({
            "pli": pli,
            "graine": graine,
            "sensibilite": fenetres["sensibilite"],
            "specificite": fenetres["specificite"],
            "f1": fenetres["f1"],
            "auc": fenetres["auc"],
            "chutes_detectees": par_clip["chutes_detectees"] / par_clip["nb_chutes"],
            "normales_reconnues": par_clip["normales_reconnues"] / par_clip["nb_normales"],
            "delai_median": delais_detection(un, clips)["delai"].median(),
            "fausses_alertes_min": fausses_alertes_par_minute(un, clips),
        })
    return pd.DataFrame(lignes)