"""Application Streamlit : prédiction des résiliations d'abonnés.

Lancer avec :
    streamlit run app.py
(après avoir exécuté une fois : python entrainer_modele.py)
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

DOSSIER = Path(__file__).parent

st.set_page_config(page_title="Résiliations d'abonnés", page_icon="📉", layout="wide")

# ---------------------------------------------------------------- chargement

CHEMIN_MODELE = DOSSIER / "modele_churn.joblib"
CHEMIN_LISTE = DOSSIER / "clients_a_risque.csv"
CHEMIN_DONNEES = DOSSIER / "abonnes_propre.csv"


def modele_utilisable(paquet):
    """Vérifie que le modèle sauvegardé fonctionne dans cet environnement."""
    try:
        cols = paquet["colonnes"]
        test = pd.DataFrame([dict.fromkeys(cols, 0)], columns=cols).astype(float)
        paquet["modele"].predict_proba(test)
        return True
    except Exception:
        return False


@st.cache_resource(show_spinner="Chargement du modèle...")
def charger_tout():
    """Charge le modèle sauvegardé ; s'il est illisible (autre version de
    scikit-learn), le réentraîne à partir des données nettoyées."""
    paquet, liste = None, None
    if CHEMIN_MODELE.exists():
        try:
            candidat = joblib.load(CHEMIN_MODELE)
            if modele_utilisable(candidat):
                paquet = candidat
        except Exception:
            paquet = None
    if paquet is None and CHEMIN_DONNEES.exists():
        from entrainer_modele import entrainer

        paquet, liste = entrainer(DOSSIER)
    if liste is None and CHEMIN_LISTE.exists():
        liste = pd.read_csv(CHEMIN_LISTE)
    return paquet, liste


paquet, liste_clients = charger_tout()
if paquet is None:
    st.error(
        "Impossible de charger le modèle : ni modele_churn.joblib ni abonnes_propre.csv "
        "n'ont été trouvés dans le dossier de l'application."
    )
    st.stop()

modele = paquet["modele"]
colonnes = paquet["colonnes"]
departements = paquet["departements"]
defauts = paquet["defauts"]
scores_actifs = paquet["scores_actifs"]

# ---------------------------------------------------------------- libellés

LIBELLES = {
    "age": "Âge",
    "appels_min": "Minutes d'appels",
    "data_mo": "Data consommée",
    "sms": "SMS",
    "depense_fcfa": "Dépense",
    "nb_recharges": "Nombre de recharges",
    "reclamations_3m": "Réclamations (3 mois)",
    "note_reseau": "Note du réseau",
    "variation_conso_pct": "Variation de consommation",
    "note_reseau_manquante": "Note du réseau non renseignée",
    "age_manquant": "Âge non renseigné",
    "anciennete_mois": "Ancienneté",
    "zone_urbaine": "Zone urbaine",
    "type_offre_prepaye": "Offre prépayée",
    "mobile_money_oui": "Utilise le mobile money",
}


def libelle(colonne):
    if colonne.startswith("departement_"):
        return "Département : " + colonne.split("_", 1)[1]
    return LIBELLES.get(colonne, colonne)


def construire_ligne(v):
    """Transforme les réponses du formulaire en une ligne au format du modèle."""
    ligne = dict.fromkeys(colonnes, 0)
    for nom in [
        "age", "appels_min", "data_mo", "sms", "depense_fcfa", "nb_recharges",
        "reclamations_3m", "note_reseau", "variation_conso_pct", "anciennete_mois",
    ]:
        ligne[nom] = v[nom]
    ligne["note_reseau_manquante"] = int(v["note_inconnue"])
    ligne["age_manquant"] = int(v["age_inconnu"])
    categories = {
        "departement_" + v["departement"]: 1,
        "zone_urbaine": int(v["zone"] == "urbaine"),
        "type_offre_prepaye": int(v["type_offre"] == "prepaye"),
        "mobile_money_oui": int(v["mobile_money"] == "oui"),
    }
    for nom, valeur in categories.items():
        if nom in ligne:  # la modalité de référence n'a pas de colonne
            ligne[nom] = valeur
    return pd.DataFrame([ligne], columns=colonnes).astype(float)


def facteurs(ligne):
    """Effet de chaque variable sur le score, par rapport à un client moyen."""
    scaler, clf = modele[0], modele[-1]
    z = (ligne.values[0] - scaler.mean_) / scaler.scale_
    return pd.Series(z * clf.coef_[0], index=colonnes)


# ---------------------------------------------------------------- en-tête

st.title("Prédiction des résiliations d'abonnés")
st.caption(
    "Estime le risque qu'un abonné résilie son contrat, et repère les clients "
    "à contacter en priorité."
)

onglet_client, onglet_liste, onglet_perf = st.tabs(
    ["Évaluer un client", "Clients à risque", "Performances du modèle"]
)

# ---------------------------------------------------------------- onglet 1

with onglet_client:
    saisie, resultat = st.columns([3, 2], gap="large")

    with saisie:
        st.subheader("Profil du client")
        a, b, c = st.columns(3)
        with a:
            type_offre = st.selectbox(
                "Type d'offre", ["prepaye", "postpaye"],
                format_func=lambda x: "Prépayé" if x == "prepaye" else "Postpayé",
                key="type_offre",
            )
            zone = st.selectbox("Zone", ["urbaine", "rurale"], format_func=str.capitalize, key="zone")
        with b:
            departement = st.selectbox(
                "Département", departements,
                index=departements.index("Atlantique") if "Atlantique" in departements else 0,
                key="departement",
            )
            mobile_money = st.radio(
                "Mobile money", ["oui", "non"], format_func=str.capitalize,
                horizontal=True, index=1, key="mobile_money",
            )
        with c:
            age_inconnu = st.checkbox("Âge inconnu", key="age_inconnu")
            age = st.number_input(
                "Âge", min_value=18, max_value=80, value=int(round(defauts["age"])),
                disabled=age_inconnu, key="age",
            )
            if age_inconnu:
                age = defauts["age"]
            anciennete = st.slider(
                "Ancienneté (mois)", 1, 156, int(round(defauts["anciennete_mois"])), key="anciennete"
            )

        st.subheader("Usage mensuel")
        d, e, f = st.columns(3)
        with d:
            appels = st.number_input(
                "Minutes d'appels", min_value=0, max_value=2500,
                value=int(round(defauts["appels_min"])), step=10, key="appels",
            )
            sms = st.number_input(
                "SMS envoyés", min_value=0, max_value=400,
                value=int(round(defauts["sms"])), key="sms",
            )
        with e:
            data = st.number_input(
                "Data (Mo)", min_value=0, max_value=50000,
                value=int(round(defauts["data_mo"])), step=100, key="data",
            )
            depense = st.number_input(
                "Dépense (FCFA)", min_value=0, max_value=170000,
                value=int(round(defauts["depense_fcfa"])), step=500, key="depense",
            )
        with f:
            if type_offre == "postpaye":
                recharges = st.number_input(
                    "Nombre de recharges", min_value=1, max_value=1, value=1,
                    disabled=True, key="recharges_post",
                    help="Dans les données, les clients postpayés ont toujours 1 recharge.",
                )
            else:
                recharges = st.number_input(
                    "Nombre de recharges", min_value=1, max_value=160,
                    value=int(round(defauts["nb_recharges"])), key="recharges_pre",
                )
            variation = st.slider(
                "Variation de consommation (%)", -80.0, 55.0,
                float(round(defauts["variation_conso_pct"], 1)), step=0.5, key="variation",
                help="Évolution de la consommation récente par rapport à la période précédente.",
            )

        st.subheader("Satisfaction")
        g, h = st.columns(2)
        with g:
            reclamations = st.slider("Réclamations sur 3 mois", 0, 5, 0, key="reclamations")
        with h:
            note_inconnue = st.checkbox("Note du réseau non renseignée", key="note_inconnue")
            note = st.slider(
                "Note du réseau (1 à 5)", 1, 5, int(round(defauts["note_reseau"])),
                disabled=note_inconnue, key="note",
            )
            if note_inconnue:
                note = defauts["note_reseau"]

    valeurs = {
        "type_offre": type_offre, "zone": zone, "departement": departement,
        "mobile_money": mobile_money, "age": float(age), "age_inconnu": age_inconnu,
        "anciennete_mois": float(anciennete), "appels_min": float(appels), "sms": float(sms),
        "data_mo": float(data), "depense_fcfa": float(depense), "nb_recharges": float(recharges),
        "variation_conso_pct": float(variation), "reclamations_3m": float(reclamations),
        "note_reseau": float(note), "note_inconnue": note_inconnue,
    }
    ligne = construire_ligne(valeurs)
    score = float(modele.predict_proba(ligne)[0, 1])
    centile = float((scores_actifs < score).mean() * 100)
    part_haute = max(1, round(100 - centile))

    with resultat:
        st.subheader("Résultat")
        if centile >= 50:
            position = f"Parmi les {part_haute} % les plus exposés"
        else:
            position = f"Parmi les {max(1, round(centile))} % les moins exposés"
        st.metric("Position parmi les clients actifs", position)
        st.progress(min(int(round(centile)), 100) / 100)

        if centile >= 90:
            st.error("Risque très élevé. Ce client est à contacter en priorité.")
        elif centile >= 70:
            st.warning("Risque élevé. Ce client fait partie des 30 % les plus exposés.")
        elif centile >= 50:
            st.info("Risque moyen. Ce client est dans la moitié la plus exposée.")
        else:
            st.success("Risque faible. Ce client est dans la moitié la moins exposée.")

        st.markdown("**Ce qui pèse le plus dans ce résultat**")
        effets = facteurs(ligne)
        top = effets.reindex(effets.abs().sort_values(ascending=False).index)[:6]
        top.index = [libelle(i) for i in top.index]
        st.bar_chart(top.sort_values(), horizontal=True, color="#2f6f8f")
        st.caption(
            "Effet par rapport à un client moyen. Une barre vers la droite augmente "
            "le risque, une barre vers la gauche le réduit."
        )

        with st.expander("Comment lire ce résultat"):
            st.write(
                f"Score brut du modèle : {score:.2f}. Ce score sert à **classer** les clients, "
                "ce n'est pas une probabilité : il ne faut pas lire « 0,80 » comme "
                "« 80 % de chances de partir ». La position parmi les clients actifs est "
                "plus parlante : contacter les 30 % les plus exposés permet de toucher "
                "environ 80 % des futurs départs."
            )

# ---------------------------------------------------------------- onglet 2

with onglet_liste:
    liste = liste_clients
    if liste is None:
        st.warning(
            "Le fichier clients_a_risque.csv est introuvable. "
            "Exécute « python entrainer_modele.py » pour le générer."
        )
    else:
        st.subheader("Clients actifs classés par risque")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            part = st.slider("Part des clients les plus exposés (%)", 5, 50, 30, step=5, key="part")
        with p2:
            f_offre = st.multiselect("Type d'offre", sorted(liste["type_offre"].unique()), key="f_offre")
        with p3:
            f_zone = st.multiselect("Zone", sorted(liste["zone"].unique()), key="f_zone")
        with p4:
            f_dep = st.multiselect("Département", sorted(liste["departement"].unique()), key="f_dep")

        n = int(len(liste) * part / 100)
        vue = liste.head(n)
        if f_offre:
            vue = vue[vue["type_offre"].isin(f_offre)]
        if f_zone:
            vue = vue[vue["zone"].isin(f_zone)]
        if f_dep:
            vue = vue[vue["departement"].isin(f_dep)]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Clients affichés", f"{len(vue):,}".replace(",", " "))
        if len(vue):
            m2.metric("Note réseau moyenne", f"{vue['note_reseau'].mean():.1f}")
            m3.metric("Réclamations moyennes", f"{vue['reclamations_3m'].mean():.2f}")
            m4.metric("Variation de conso moyenne", f"{vue['variation_conso_pct'].mean():.1f} %")

        affichage = vue.rename(columns={
            "id_client": "Client", "score_risque": "Score", "type_offre": "Offre",
            "zone": "Zone", "departement": "Département", "note_reseau": "Note réseau",
            "reclamations_3m": "Réclamations", "variation_conso_pct": "Variation conso (%)",
            "depense_fcfa": "Dépense (FCFA)",
        })
        st.dataframe(affichage, hide_index=True)
        st.download_button(
            "Télécharger la liste (CSV)",
            affichage.to_csv(index=False).encode("utf-8"),
            file_name="clients_a_contacter.csv",
            mime="text/csv",
            disabled=len(vue) == 0,
        )

# ---------------------------------------------------------------- onglet 3

with onglet_perf:
    st.subheader("Performances du modèle")
    st.caption("Mesurées sur 1 188 clients du jeu de test, dont 172 départs réels.")
    q1, q2, q3 = st.columns(3)
    q1.metric("ROC-AUC (validation croisée)", "0,895", help="0,5 = hasard, 1 = parfait.")
    q2.metric("Départs détectés", "74 %", help="Part des clients qui ont résilié et que le modèle a signalés.")
    q3.metric("Alertes justes", "42 %", help="Part des clients signalés qui ont réellement résilié.")

    st.markdown("**Combien de départs capte-t-on selon la part de clients contactés ?**")
    st.table(pd.DataFrame({
        "Clients contactés": ["10 %", "20 %", "30 %", "40 %"],
        "Départs captés": ["46 %", "65 %", "80 %", "86 %"],
        "Alertes justes": ["67 %", "47 %", "39 %", "31 %"],
    }))

    st.markdown("**Limites à garder en tête**")
    st.markdown(
        "- Le score classe les clients ; ce n'est pas une probabilité.\n"
        "- La variation de consommation doit être mesurée **avant** la résiliation, "
        "sinon les performances réelles seront plus faibles.\n"
        "- Le modèle repose sur une photo à un instant donné : il doit être "
        "réentraîné avec des données récentes.\n"
        "- Les associations observées ne prouvent pas des causes."
    )
