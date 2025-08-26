# app.py   
# ------------------------------------------------------------
# Basis Risk – Interface Web pour la modélisation du risque de base
# Auteur : Marwa | Optimisé pour Streamlit
# ------------------------------------------------------------

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from arch import arch_model
import statsmodels.api as sm
from scipy.stats import linregress
from statsmodels.tsa.stattools import adfuller

st.set_page_config(page_title="RiskBase Pro", layout="wide")

# --- Logo et titre ---
st.sidebar.image("logo_bcp.png", use_container_width=True)
st.sidebar.title("Risque de Base")
st.sidebar.subheader("Banque Centrale Populaire")

# --- Menu ---
menu = ["Accueil", "Analyse Risque de Base", "Simulation de Couverture", "À propos"]
choice = st.sidebar.radio("Navigation", menu)

# ====================== ACCUEIL ======================
if choice == "Accueil":
    st.markdown('<h1 style="color:#FF8C00">– Gestion et Modélisation du Risque de Base –</h1>', unsafe_allow_html=True)
    st.markdown("""
    Bienvenue dans cet interface Web , développée pour analyser et simuler le risque de base entre actifs physiques et futures.

    *Objectif :*
    - Évaluer et modéliser le risque de base
    - Calculer le hedge ratio optimal et l’efficacité de couverture
    - Fournir un outil interactif pour la prise de décision
    
    Sélectionnez une option dans le menu à gauche pour commencer.
    """)

# ====================== ANALYSE RISQUE DE BASE ======================
elif choice == "Analyse Risque de Base":
    st.markdown('<h1 style="color:#FF8C00">Analyse du Risque de Base</h1>', unsafe_allow_html=True)
    
    # --- Sélection des actifs ---
    st.subheader("Choix des actifs")
    actif_couvert = st.text_input("Actif à couvrir (ex: HO=F)", "HO=F")
    actif_couverture = st.text_input("Actif de couverture (ex: BZ=F)", "BZ=F")
    
    # --- Conversion unités ---
    conversion_factors = {
        "USD/baril": 1,
        "USD/gallon": 42,
        "USD/litre": 158.987,
        "USD/m3": 6.2898,
        "USD/tonne": 1/7.33
    }
    
    unit_couvert = st.selectbox("Unité de l'actif à couvrir", list(conversion_factors.keys()))
    unit_couverture = st.selectbox("Unité de l'actif de couverture", list(conversion_factors.keys()))
    
    # --- Sélection période ---
    st.subheader("Période d'analyse")
    start_date = st.date_input("Date de début")
    end_date = st.date_input("Date de fin")
    
    if st.button("Importer et analyser"):
        # --- Téléchargement données ---
        data1 = yf.download(actif_couvert, start=start_date, end=end_date)["Close"]
        data2 = yf.download(actif_couverture, start=start_date, end=end_date)["Close"]
        
        # --- Conversion en USD/baril ---
        factor1 = conversion_factors.get(unit_couvert, 1)
        factor2 = conversion_factors.get(unit_couverture, 1)
        
        if factor1 != 1:
            data1 = data1 * factor1
            st.info(f"Conversion de {actif_couvert} ({unit_couvert}) en USD/baril appliquée.")
        if factor2 != 1:
            data2 = data2 * factor2
            st.info(f"Conversion de {actif_couverture} ({unit_couverture}) en USD/baril appliquée.")
        
        # --- DataFrame ---
        df = pd.concat([data1, data2], axis=1)
        df.columns = [actif_couvert, actif_couverture]
        df.dropna(inplace=True)
        
        st.subheader("Données importées")
        st.dataframe(df.tail(10))
        
        # --- Visualisation des prix ---
        st.subheader("Évolution des prix")
        st.line_chart(df)
        
        # --- Calcul de la base ---
        df['Base'] = df[actif_couvert] - df[actif_couverture]
        st.subheader("Base (Actif à couvrir - Actif de couverture)")
        st.line_chart(df['Base'])
        
        # --- Rendements et corrélation ---
        returns = df[[actif_couvert, actif_couverture]].pct_change().dropna()
        correlation = returns[actif_couvert].corr(returns[actif_couverture])
        st.write(f"Corrélation entre les rendements : *{correlation:.4f}*")
        if correlation > 0.7:
            st.success("La corrélation est forte → actif de couverture pertinent")
        else:
            st.warning("Corrélation faible → prudence dans le choix de l'actif de couverture")
        
        # --- Test de stationnarité (ADF) ---
        adf_result = adfuller(df['Base'].dropna())
        st.write(f"Statistique ADF : {adf_result[0]:.4f}, p-value : {adf_result[1]:.4f}")
        if adf_result[1] < 0.05:
            st.success("La base est stationnaire")
        else:
            st.warning("La base n'est pas stationnaire")
        
        # --- Modélisation GARCH(1,1) ---
        st.subheader("Volatilité conditionnelle (GARCH 1,1)")
        returns_base = df['Base'].pct_change().dropna()
        garch_model = arch_model(returns_base, vol='Garch', p=1, q=1)
        garch_fit = garch_model.fit(disp='off')
        st.text(garch_fit.summary())
        
        # --- Graphique volatilité conditionnelle ---
        vol = garch_fit.conditional_volatility
        st.subheader("Graphique de la volatilité conditionnelle")
        fig, ax = plt.subplots(figsize=(10,4))
        ax.plot(vol, color='red', label='Volatilité conditionnelle GARCH')
        ax.set_title('Volatilité conditionnelle estimée par GARCH(1,1)')
        ax.set_xlabel('Date')
        ax.set_ylabel('Volatilité')
        ax.legend()
        st.pyplot(fig)
        
        # --- Hedge ratio ---
        dS = df[actif_couvert].pct_change().dropna()
        dF = df[actif_couverture].pct_change().dropna()
        df_reg = pd.concat([dS, dF], axis=1).dropna()
        df_reg.columns = ['dS', 'dF']
        X = sm.add_constant(df_reg['dF'])
        model = sm.OLS(df_reg['dS'], X).fit()
        h_star = model.params['dF']
        rho = df_reg['dS'].corr(df_reg['dF'])
        sigma_S = df_reg['dS'].std()
        sigma_F = df_reg['dF'].std()
        h_theory = rho * (sigma_S / sigma_F)
        var_unhedged = df_reg['dS'].var()
        var_hedged = model.resid.var()
        hedging_efficiency = 1 - (var_hedged / var_unhedged)
        
        st.write(f"Hedge ratio (régression) : *{h_star:.4f}*")
        st.write(f"Hedge ratio théorique : *{h_theory:.4f}*")
        st.write(f"Efficacité de la couverture : *{hedging_efficiency:.2%}*")

# ====================== SIMULATION DE COUVERTURE ======================
elif choice == "Simulation de Couverture":
    st.markdown('<h1 style="color:#FF8C00">Simulation de Couverture</h1>', unsafe_allow_html=True)
    
    # --- Choix Achat/Vente ---
    position = st.selectbox("Type de position", ["Achat", "Vente"])
    
    actif_couvert = st.text_input("Actif à couvrir (ex: HO=F)", "HO=F", key='sim1')
    actif_couverture = st.text_input("Actif de couverture (ex: BZ=F)", "BZ=F", key='sim2')
    
    quantite = st.number_input("Quantité à couvrir (barils)", 1000)
    contrat_taille = st.number_input("Taille d'un contrat futures", 1000)
    F1 = st.number_input("Prix futures initial (USD/baril)", 0.0)
    S2 = st.number_input("Prix spot final (USD/baril)", 0.0)
    F2 = st.number_input("Prix futures final (USD/baril)", 0.0)
    
    if st.button("Simuler la couverture"):
        b2 = S2 - F2
        prix_effectif = F1 + b2
        N_star = quantite / contrat_taille
        st.write(f"Base finale : {b2:.2f} USD/baril")
        st.write(f"Prix effectif après couverture : {prix_effectif:.2f} USD/baril")
        st.write(f"Nombre de contrats à engager : {int(round(N_star))}")
        
        # Graphique efficacité couverture
        fig, ax = plt.subplots()
        ax.bar(['Base finale', 'Prix futures initial'], [b2, F1], color=['green', 'blue'])
        ax.set_ylabel('USD/baril')
        ax.set_title('Composition du prix effectif')
        st.pyplot(fig)
        
        # Interprétation automatique
        if position == "Achat":
            if prix_effectif < S2:
                st.success(f"Couverture efficace : prix payé {prix_effectif:.2f} < spot {S2:.2f}")
            else:
                st.warning(f"Couverture moins efficace : prix payé {prix_effectif:.2f} > spot {S2:.2f}")
        else:  # Vente
            if prix_effectif > S2:
                st.success(f"Couverture efficace : prix reçu {prix_effectif:.2f} > spot {S2:.2f}")
            else:
                st.warning(f"Couverture moins efficace : prix reçu {prix_effectif:.2f} < spot {S2:.2f}")

# ====================== A PROPOS ======================
elif choice == "À propos":
    st.markdown('<h1 style="color:#FF8C00">À propos</h1>', unsafe_allow_html=True)
    st.markdown("""
    Cet interface web a été développée dans le cadre de mon *stage à la Banque Centrale Populaire*, 
    en tant qu’étudiante ingénieure en *Finance de Marché et Actuariat* à la *Faculté des Sciences et Techniques de Marrakech*.
    
    ### Objectifs
    - Évaluer et *modéliser le risque de base*
    - Calculer le *hedge ratio optimal* et l’*efficacité*
    - Simuler le *prix effectif après couverture* 
    - Fournir un *outil interactif* pour la décision
    
    ### Fonctionnalités
    - Analyse (prix, base, corrélation, ADF, GARCH, h*)
    - Simulation dynamique *Achat/Vente*
    - Graphiques clairs et lisibles
    
    *Contact :* m.aitlaqddieme5742@uca.ac.ma

    © 2025 – Projet académique
    """)
