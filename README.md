# Prédiction des résiliations d'abonnés télécoms

Projet d'analyse de données et de Machine Learning : prédire quels abonnés vont résilier leur contrat, afin de cibler les actions de fidélisation. Une application Streamlit permet d'évaluer un client et de consulter la liste des clients à risque.

## Contenu du dossier

| Fichier | Rôle |
|---|---|
| `abonnes_brut_graine7.csv` | Données brutes (6 120 lignes, 17 colonnes) |
| `abonnes_propre.csv` | Données nettoyées (5 940 clients, 20 colonnes) |
| Le notebook (`.ipynb`) | Nettoyage, exploration, modélisation et évaluation |
| `entrainer_modele.py` | Entraîne le modèle final et le sauvegarde |
| `app.py` | Application Streamlit |
| `modele_churn.joblib` | Modèle sauvegardé (généré par `entrainer_modele.py`) |
| `clients_a_risque.csv` | Clients actifs classés par risque (généré par `entrainer_modele.py`) |
| `requirements.txt` | Bibliothèques nécessaires |

## Installation

Python 3.10 ou plus récent est recommandé.

```
pip install -r requirements.txt
```

## Utilisation

**1. Entraîner et sauvegarder le modèle** (une seule fois, ou après une mise à jour des données) :

```
python entrainer_modele.py
```

Cette commande lit `abonnes_propre.csv` et crée `modele_churn.joblib` et `clients_a_risque.csv`.

**2. Lancer l'application :**

```
python -m streamlit run app.py
```

L'application s'ouvre dans le navigateur à l'adresse `http://localhost:8501`. Elle contient trois onglets :

- **Évaluer un client** : on saisit le profil d'un abonné et on obtient sa position de risque parmi les clients actifs, ainsi que les facteurs qui pèsent le plus dans le résultat.
- **Clients à risque** : liste des clients actifs classés par risque, avec filtres et export CSV.
- **Performances du modèle** : chiffres clés et limites.

Sous Windows, si la commande `python` n'est pas reconnue, utiliser le chemin complet de l'interpréteur, par exemple :

```
& 'D:\PythonIA\python.exe' -m streamlit run app.py
```

## Méthode

1. **Nettoyage** : suppression de 120 doublons, harmonisation de la cible et des variables catégorielles, conversion de la dépense en nombre, lecture de trois formats de dates, traitement des codes d'erreur (âge 0 ou 999, valeurs négatives), correction d'une erreur d'unité (Ko saisis à la place de Mo), imputation des valeurs manquantes avec indicateurs de valeur manquante, création de l'ancienneté.
2. **Exploration** : taux de résiliation selon chaque variable (tableaux et graphiques).
3. **Préparation** : encodage des variables catégorielles, séparation 80 % entraînement / 20 % test avec stratification.
4. **Modélisation** : régression logistique et forêt aléatoire, avec pondération des classes pour tenir compte du déséquilibre (14,5 % de résiliations).
5. **Évaluation** : matrice de confusion, precision, recall, F1, ROC-AUC, validation croisée sur 5 découpages.

## Résultats

| Modèle | ROC-AUC (validation croisée) | Départs détectés | Alertes justes |
|---|---|---|---|
| Régression logistique (retenue) | 0,895 | 74 % | 42 % |
| Forêt aléatoire | 0,880 | 62 % | 50 % |

En contactant les 30 % de clients les plus exposés, on atteint environ 80 % des futurs départs.

Variables les plus influentes : variation de consommation, dépense, note du réseau, ancienneté, réclamations, type d'offre et utilisation du mobile money.

## Limites

- Le score du modèle sert à **classer** les clients, ce n'est pas une probabilité.
- La variable `variation_conso_pct` doit être mesurée **avant** la résiliation, sinon les performances réelles sont plus faibles que celles annoncées.
- Les associations observées ne prouvent pas des relations de cause à effet.
- Le modèle repose sur une photo à un instant donné : il doit être réentraîné avec des données récentes.
