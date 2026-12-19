"""Entraîne le modèle final de prédiction de résiliation et le sauvegarde.

À lancer une seule fois (puis à chaque mise à jour des données) :
    python entrainer_modele.py

Entrée  : abonnes_propre.csv   (dans le même dossier)
Sorties : modele_churn.joblib  (modèle + informations utiles à l'application)
          clients_a_risque.csv (clients actifs classés par risque)
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DOSSIER = Path(__file__).parent

df = pd.read_csv(DOSSIER / "abonnes_propre.csv")

# Cible : 1 = a résilié
y = (df["resilie"] == "oui").astype(int)

# Variables explicatives (mêmes choix que dans le notebook)
X = df.drop(columns=["id_client", "date_activation", "motif_resiliation", "resilie"])
X = pd.get_dummies(
    X,
    columns=["departement", "zone", "type_offre", "mobile_money"],
    drop_first=True,
    dtype=int,
)

# Modèle : régression logistique, résiliations pondérées pour le déséquilibre
modele = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
)
modele.fit(X, y)

# Scores de tous les clients encore actifs (sert à situer un nouveau client)
actifs = df[df["resilie"] == "non"].copy()
scores_actifs = modele.predict_proba(X.loc[actifs.index])[:, 1]

# Valeurs par défaut proposées dans l'application (médianes)
colonnes_numeriques = [
    "age", "appels_min", "data_mo", "sms", "depense_fcfa", "nb_recharges",
    "reclamations_3m", "note_reseau", "variation_conso_pct", "anciennete_mois",
]
defauts = {c: float(df[c].median()) for c in colonnes_numeriques}

joblib.dump(
    {
        "modele": modele,
        "colonnes": X.columns.tolist(),
        "departements": sorted(df["departement"].unique().tolist()),
        "defauts": defauts,
        "scores_actifs": scores_actifs,
    },
    DOSSIER / "modele_churn.joblib",
)

# Liste des clients actifs classés par risque
actifs["score_risque"] = scores_actifs.round(4)
colonnes_liste = [
    "id_client", "score_risque", "type_offre", "zone", "departement",
    "note_reseau", "reclamations_3m", "variation_conso_pct", "depense_fcfa",
]
liste = actifs.sort_values("score_risque", ascending=False)[colonnes_liste]
liste.to_csv(DOSSIER / "clients_a_risque.csv", index=False)

print("Modèle sauvegardé :", DOSSIER / "modele_churn.joblib")
print("Variables du modèle :", X.shape[1])
print("Clients actifs classés :", len(liste))
