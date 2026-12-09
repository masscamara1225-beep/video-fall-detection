# Détection de chutes en vidéo

Projet final du cours d'apprentissage profond (Master 2 IA, UFHB).

Ce projet détecte les chutes de personnes âgées dans des vidéos.
Il compare un modèle classique (CNN + LSTM) à un Transformer vidéo (VideoMAE),
puis combine l'image et le squelette du corps.
Le modèle est entraîné sur GMDCSA-24 et testé sur un autre jeu de données, UR Fall.

## Auteurs

- CAMARA Massaram
- KRIZO Gaulley Serge Arnaud

Enseignant : Dr AYIKPA Kacoutchy Jean

## Organisation du dépôt

| Dossier | Contenu |
| --- | --- |
| `configs/` | Fichiers de configuration des expériences |
| `data/` | Données (non envoyées sur GitHub) et fichiers de découpage |
| `scripts/` | Téléchargement des données, extraction du squelette |
| `src/` | Code réutilisable : données, modèles, entraînement, métriques |
| `notebooks/` | Un notebook par étape |
| `results/` | Tableaux de résultats et prédictions |
| `figures/` | Graphiques du rapport |
| `app/` | Application de démonstration |
| `report/` | Rapport et diapositives |

## Installation

