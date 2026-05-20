import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.graph_objects as go

# --- 1. CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="New RC Lens", 
    page_icon="🔴🟡", 
    layout="wide"
)

# Injection de styles CSS personnalisés (Correction des boutons)
st.markdown("""
    <style>
    .reportview-container { background-color: #F8F9FA; }
    
    /* Forcer le centrage de TOUS les conteneurs de boutons */
    div[data-testid="stButton"] {
        display: flex;
        justify-content: center;
        width: 100%;
        margin-top: 5px;
    }
    
    /* Uniformisation stricte des boutons Primary et Secondary pour éviter les sauts */
    button[kind="primary"], button[kind="secondary"] {
        border-radius: 6px !important;
        padding: 6px 15px !important;
        font-weight: bold !important;
        transition: all 0.3s ease !important;
    }
    
    /* Forcer le texte des boutons */
    button[kind="primary"] p, button[kind="secondary"] p {
        font-weight: bold !important;
        margin: 0 !important;
    }
    
    /* Design du bouton actif (Primary) */
    button[kind="primary"] { 
        background-color: #0F0F0F !important; 
        border: 1px solid #FFFFFF !important; 
        color: #FFFFFF !important;
    }
    
    /* Design du bouton inactif (Secondary) */
    button[kind="secondary"] {
        background-color: #1A1A1A !important;
        border: 1px solid #444444 !important;
        color: #A0A0A0 !important;
    }
    
    /* Effet de survol identique pour les deux */
    button[kind="primary"]:hover, button[kind="secondary"]:hover {
        background-color: #2D2D2D !important;
        border-color: #FFFFFF !important;
        color: #FFFFFF !important;
    }
    
    /* Style spécifique pour le conteneur des paramètres */
    div[data-testid="stExpander"] {
        background-color: #0F0F0F;
        border: 1px solid #333333;
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# --- 2. INITIALISATION DU SESSION STATE ---
if 'selected_player' not in st.session_state:
    st.session_state.selected_player = None

if 'app_mode' not in st.session_state:
    st.session_state.app_mode = "Recommandations"

# Titre centré
st.markdown("<h1 style='text-align: center;'>🔴🟡 RC Lens <br> La nouvelle génération</h1>", unsafe_allow_html=True)

# --- NAVIGATION ENTRE LES 2 PARTIES ---
col_nav1, col_nav2, col_nav3, col_nav4 = st.columns([1.5, 2, 2, 1.5])
with col_nav2:
    if st.button("Recommandations", type="primary" if st.session_state.app_mode == "Recommandations" else "secondary", use_container_width=True):
        st.session_state.app_mode = "Recommandations"
        st.rerun()
with col_nav3:
    if st.button("Recherches", type="primary" if st.session_state.app_mode == "Recherches" else "secondary", use_container_width=True):
        st.session_state.app_mode = "Recherches"
        st.rerun()

st.divider()

# --- 3. CHARGEMENT ET PRÉPARATION DES DONNÉES ---
@st.cache_resource
def load_model():
    return joblib.load('models/xgboost_club.joblib')

@st.cache_data
def load_and_prepare_data():
    df = pd.read_csv('data/football_data_clean.csv')
            
    possible_value_cols = ['value_eur', 'value', 'prix', 'valeur']
    target_col = None
    for col in possible_value_cols:
        if col in df.columns:
            target_col = col
            break
            
    features_cols = [
        'age', 'height_cm', 'weight_kg', 'overall', 'potential', 'weak_foot', 
        'skill_moves', 'contract_years_left', 'pace', 'shooting', 'passing', 
        'dribbling', 'defending', 'physic'
    ]
    
    for c in features_cols:
        if c in df.columns:
            df[c] = df[c].fillna(df[c].median() if df[c].dtype != object else 0)
            
    stats_cols = ['pace', 'shooting', 'passing', 'dribbling', 'defending', 'physic', 'overall', 'age']
    for c in stats_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0).astype(int)
    
    model = load_model()
    X = df[features_cols]
    
    df['valeur_predite_ia'] = np.round(np.clip(model.predict(X), 0, None), -4)
    df['valeur_reelle_marche'] = df[target_col]
    df['potentiel_sous_cote'] = np.round(df['valeur_predite_ia'] - df['valeur_reelle_marche'], -4)
    df['est_sous_cote'] = df['potentiel_sous_cote'] > 0
    
    return df

with st.spinner("🧠 Synchronisation des algorithmes IA et de la base de données..."):
    df_players = load_and_prepare_data()

col_nom = 'short_name'

# --- 4. COMPOSANT DE RENDU D'UN JOUEUR SUR LE TERRAIN ---
def render_player_card(nom_recherche, df, mini=False):
    match = df[df[col_nom].astype(str).str.contains(nom_recherche, case=False, na=False)]
    
    if match.empty:
        st.markdown(f"""
        <div style="border: 1px solid #333333; padding: 15px; border-radius: 8px; text-align: center; background-color: #0F0F0F; color: #777;">
            <b style="font-size: 14px;">{nom_recherche}</b><br>
            <span style="font-size: 11px;">Non référencé</span>
        </div>
        """, unsafe_allow_html=True)
        return

    player_data = match.iloc[0]
    nom_affiche = player_data[col_nom]
    overall = player_data['overall']
    age = player_data['age']
    ecart = player_data['potentiel_sous_cote']
    
    est_sous_cote = ecart >= 0
    label_ecart = "SOUS COTÉ" if est_sous_cote else "SUR COTÉ"
    color_ecart = "#4CAF50" if est_sous_cote else "#E63946" 
    signe_ecart = "+" if est_sous_cote else ""
    
    card_height = "125px" if mini else "145px"
    title_size = "16px" if mini else "18px"
    text_size = "12px" if mini else "14px"
    
    html_carte = f"""
    <div style="background-color: #0F0F0F; border: 1px solid #333333; height: {card_height}; padding: 15px; border-radius: 8px; display: flex; flex-direction: column; justify-content: center; align-items: center; color: #FFFFFF; text-align: center;">
        <b style="font-size: {title_size}; margin-bottom: 6px;">{nom_affiche}</b>
        <span style="font-size: {text_size}; color: #CCCCCC; margin-bottom: 3px;">GEN: {overall}</span>
        <span style="font-size: {text_size}; color: #CCCCCC; margin-bottom: 8px;">{age} ans</span>
        <span style="color: {color_ecart}; font-weight: bold; font-size: {text_size};">{label_ecart} : {signe_ecart}{ecart:,.0f} €</span>
    </div>
    """
        
    st.markdown(html_carte.replace(',', ' '), unsafe_allow_html=True)
    
    # ❌ ERREUR CORRIGÉE ICI : Plus aucune sous-colonne pour le bouton
    # Streamlit le centrera tout seul grâce à notre CSS global
    if st.button("ANALYSER", key=f"btn_{nom_recherche}_{mini}", type="primary"):
        st.session_state.selected_player = nom_recherche
        st.rerun()

# --- 5. COMPOSANT DU TERRAIN TACTIQUE ---
def display_tactical_pitch(df, mini=False):
    st.markdown("<p style='text-align: center; font-weight: bold; color: #9CA3AF; font-size: 22px; text-transform: uppercase; margin-bottom: 5px; margin-top: 15px;'>— Attaque —</p>", unsafe_allow_html=True)
    
    if not mini:
        cols_att = st.columns([1.5, 2, 2, 2, 1.5])
        idx = 1
    else:
        cols_att = st.columns([0.5, 2, 2, 2, 0.5])
        idx = 1
        
    with cols_att[idx]: render_player_card("Saïd", df, mini)
    with cols_att[idx+1]: render_player_card("Edouard", df, mini)
    with cols_att[idx+2]: render_player_card("Thauvin", df, mini)
    
    st.markdown("<p style='text-align: center; font-weight: bold; color: #9CA3AF; font-size: 22px; text-transform: uppercase; margin-bottom: 5px; margin-top: 15px;'>— Milieu —</p>", unsafe_allow_html=True)
    
    if not mini:
        cols_mid = st.columns([0.5, 2, 2, 2, 2, 0.5])
        idx = 1
    else:
        cols_mid = st.columns(4)
        idx = 0
        
    with cols_mid[idx]: render_player_card("Udol", df, mini)
    with cols_mid[idx+1]: render_player_card("Thomasson", df, mini)
    with cols_mid[idx+2]: render_player_card("Sangaré", df, mini)
    with cols_mid[idx+3]: render_player_card("Abdulhamid", df, mini)
    
    st.markdown("<p style='text-align: center; font-weight: bold; color: #9CA3AF; font-size: 22px; text-transform: uppercase; margin-bottom: 5px; margin-top: 15px;'>— Défense —</p>", unsafe_allow_html=True)
    
    if not mini:
        cols_def = st.columns([1.5, 2, 2, 2, 1.5])
        idx = 1
    else:
        cols_def = st.columns([0.5, 2, 2, 2, 0.5])
        idx = 1
        
    with cols_def[idx]: render_player_card("Sarr", df, mini)
    with cols_def[idx+1]: render_player_card("Baidoo", df, mini)
    with cols_def[idx+2]: render_player_card("Ganiou", df, mini)

# --- 6. GESTION DYNAMIQUE DU LAYOUT (REPARTI EN 50/50) ---
if st.session_state.selected_player is None:
    display_tactical_pitch(df_players, mini=False)
else:
    col_gauche, col_droite = st.columns([50, 50])
    
    with col_gauche:
        if st.button("⬅ RETOUR", type="secondary"):
            st.session_state.selected_player = None
            st.rerun()
        st.divider()
        display_tactical_pitch(df_players, mini=True)
        
    with col_droite:
        match_ref = df_players[df_players[col_nom].astype(str).str.contains(st.session_state.selected_player, case=False, na=False)]
        
        if not match_ref.empty:
            ref = match_ref.iloc[0]
            nom_complet = ref.get('long_name', ref[col_nom])
            nationalite = ref.get('nationality_name', 'Inconnue')
            positions_ref = ref.get('player_positions', 'N/A')
            if pd.isna(nationalite):
                nationalite = "Inconnue"
            
            est_sous_cote_ref = ref['potentiel_sous_cote'] >= 0
            label_ecart_ref = "SOUS COTÉ" if est_sous_cote_ref else "SUR COTÉ"
            color_ecart_ref = "#4CAF50" if est_sous_cote_ref else "#E63946"
            signe_ref = "+" if est_sous_cote_ref else ""
            
            st.markdown(f"""
            <div style="background-color: #0F0F0F; color: #FFFFFF; padding: 20px; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); margin-bottom: 25px; text-align: center; border: 1px solid #333333;">
                <b style="font-size: 22px; color: #FFFFFF;"><span style="color: #E63946;">●</span> {nom_complet}</b><br>
                <span style="font-size: 14px; color: #CCCCCC;">{ref['age']} ans | Gen: <b>{ref['overall']}</b> | {nationalite} | {positions_ref}</span>
                <div style="color: #A0A0A0; font-size: 13px; margin-top: 10px; font-weight: 500;">
                    Vitesse: <b>{ref['pace']}</b> &nbsp;|&nbsp; Tir: <b>{ref['shooting']}</b> &nbsp;|&nbsp; Passe: <b>{ref['passing']}</b> &nbsp;|&nbsp; Dribble: <b>{ref['dribbling']}</b> &nbsp;|&nbsp; Défense: <b>{ref['defending']}</b> &nbsp;|&nbsp; Physique: <b>{ref['physic']}</b>
                </div>
                <hr style="margin: 15px 0; border: 0; border-top: 1px solid #2D2D2D;">
                <div style="font-weight: bold; font-size: 14px; line-height: 1.6;">
                    PRÉDICTION : {ref['valeur_predite_ia']:,.0f} €<br>
                    REEL : {ref['valeur_reelle_marche']:,.0f} €<br>
                    <span style="color: {color_ecart_ref}; text-transform: uppercase;">{label_ecart_ref} : {signe_ref}{ref['potentiel_sous_cote']:,.0f} €</span>
                </div>
            </div>
            """.replace(',', ' '), unsafe_allow_html=True)
            
            # =========================================================
            # PARTIE LOGIQUE : SÉPARATION RECOMMANDATIONS vs RECHERCHES
            # =========================================================
            
            if st.session_state.app_mode == "Recherches":
                st.markdown("### ⚙️ Simulateur de Profils")
                st.info("💡 **Astuce pro :** Clique directement sur les chiffres au-dessus des curseurs pour taper tes valeurs au clavier !")
                with st.expander("Ajuster les critères de recrutement", expanded=True):
                    c_sl1, c_sl2 = st.columns(2)
                    
                    with c_sl1:
                        age_min, age_max = st.slider("Âge cible", 15, 45, (15, int(ref['age'])))
                        prix_min, prix_max = st.slider("Budget (€)", 0, 150000000, (0, int(ref['valeur_reelle_marche'])), step=1000000)
                        gen_min, gen_max = st.slider("Général (Gen)", 40, 99, (int(ref['overall']*0.9), 99))
                        vit_min, vit_max = st.slider("Vitesse", 0, 99, (int(ref['pace']*0.85), 99))
                        tir_min, tir_max = st.slider("Tir", 0, 99, (int(ref['shooting']*0.85), 99))
                        
                    with c_sl2:
                        opp_min, opp_max = st.slider("Sous-cote attendue (€)", -50000000, 50000000, (0, 50000000), step=1000000)
                        pas_min, pas_max = st.slider("Passe", 0, 99, (int(ref['passing']*0.85), 99))
                        dri_min, dri_max = st.slider("Dribble", 0, 99, (int(ref['dribbling']*0.85), 99))
                        def_min, def_max = st.slider("Défense", 0, 99, (int(ref['defending']*0.85), 99))
                        phy_min, phy_max = st.slider("Physique", 0, 99, (int(ref['physic']*0.85), 99))

                mask_age = df_players['age'].between(age_min, age_max)
                mask_prix = df_players['valeur_reelle_marche'].between(prix_min, prix_max)
                mask_opp = df_players['potentiel_sous_cote'].between(opp_min, opp_max)
                mask_overall = df_players['overall'].between(gen_min, gen_max)
                mask_pace = df_players['pace'].between(vit_min, vit_max)
                mask_shooting = df_players['shooting'].between(tir_min, tir_max)
                mask_passing = df_players['passing'].between(pas_min, pas_max)
                mask_dribbling = df_players['dribbling'].between(dri_min, dri_max)
                mask_defending = df_players['defending'].between(def_min, def_max)
                mask_physic = df_players['physic'].between(phy_min, phy_max)
                
            else:
                mask_age = df_players['age'] <= ref['age']
                mask_prix = df_players['valeur_reelle_marche'] <= ref['valeur_reelle_marche']
                mask_opp = df_players['est_sous_cote'] == True
                mask_overall = df_players['overall'].between(ref['overall'] * 0.90, ref['overall'] * 1.10)
                mask_pace = df_players['pace'].between(ref['pace'] * 0.90, ref['pace'] * 1.10)
                mask_shooting = df_players['shooting'].between(ref['shooting'] * 0.90, ref['shooting'] * 1.10)
                mask_passing = df_players['passing'].between(ref['passing'] * 0.90, ref['passing'] * 1.10)
                mask_dribbling = df_players['dribbling'].between(ref['dribbling'] * 0.90, ref['dribbling'] * 1.10)
                mask_defending = df_players['defending'].between(ref['defending'] * 0.90, ref['defending'] * 1.10)
                mask_physic = df_players['physic'].between(ref['physic'] * 0.90, ref['physic'] * 1.10)
            
            jumeaux = df_players[
                mask_age & mask_prix & mask_opp & 
                mask_overall & mask_pace & mask_shooting & 
                mask_passing & mask_dribbling & mask_defending & mask_physic
            ]
            
            jumeaux = jumeaux[jumeaux[col_nom] != ref[col_nom]].copy()
            
            if jumeaux.empty:
                st.warning("⚠️ Aucun profil ne correspond à ces critères sur le marché actuel. Essayez d'élargir vos filtres.")
            else:
                jumeaux['score_performance'] = jumeaux[['overall', 'pace', 'shooting', 'passing', 'dribbling', 'defending', 'physic']].mean(axis=1)
                
                id_sous_cote = jumeaux['potentiel_sous_cote'].idxmax()
                id_performant = jumeaux['score_performance'].idxmax()
                id_jeune = jumeaux['age'].idxmin()
                
                dictionnaire_etiquettes = {}
                for idx, label in zip([id_sous_cote, id_performant, id_jeune], ["Le plus sous-coté", "Le plus performant", "Le plus jeune"]):
                    if idx in dictionnaire_etiquettes:
                        dictionnaire_etiquettes[idx].append(label)
                    else:
                        dictionnaire_etiquettes[idx] = [label]
                
                index_uniques = list(dictionnaire_etiquettes.keys())
                top_remplacants = jumeaux.loc[index_uniques]
                palette_couleurs = ['#FFD700', '#00BFFF', '#4CAF50'] # Jaune, Bleu, Vert

                st.markdown(f"#### {len(top_remplacants)} profils identifiés :")
                cols_profils = st.columns(3)
                
                for count, (idx_row, row) in enumerate(top_remplacants.iterrows()):
                    c_color = palette_couleurs[count]
                    chaine_etiquettes = " & ".join(dictionnaire_etiquettes[idx_row])
                    
                    nom_r = row.get('long_name', row[col_nom])
                    age_r = row['age']
                    gen_r = row['overall']
                    pays_r = row.get('nationality_name', 'Inconnu')
                    pos_r = row.get('player_positions', 'N/A')
                    club_r = row.get('club_name', 'Inconnu')
                    if pd.isna(pays_r): pays_r = "Inconnu"
                    if pd.isna(club_r): club_r = "Inconnu"
                    
                    val_pred_r = row['valeur_predite_ia']
                    val_reel_r = row['valeur_reelle_marche']
                    ecart_r = row['potentiel_sous_cote']
                    
                    color_ec_r = "#4CAF50" if ecart_r >= 0 else "#E63946"
                    signe_ec_r = "+" if ecart_r >= 0 else ""
                    
                    html_remplacant = f"""
                    <div style="background-color: #0F0F0F; border: 1px solid #333333; padding: 15px; border-radius: 8px; color: #FFFFFF; text-align: center; height: 100%; display: flex; flex-direction: column; justify-content: space-between; margin-bottom: 15px;">
                        <div>
                            <b style="font-size: 16px; color: #FFFFFF;"><span style="color:{c_color};">●</span> {nom_r}</b><br>
                            <span style="font-size: 11px; color: #CCCCCC; line-height: 1.5; display: block; margin-top: 4px;">
                                {age_r} ans | Gen: <b>{gen_r}</b><br>
                                {pays_r} | {pos_r}<br>
                                {club_r}
                            </span>
                            <hr style="margin: 8px 0; border: 0; border-top: 1px solid #2D2D2D;">
                            <div style="color: #A0A0A0; font-size: 11px; line-height: 1.5;">
                                Vitesse: <b>{row['pace']}</b> | Tir: <b>{row['shooting']}</b><br>
                                Passe: <b>{row['passing']}</b> | Dribble: <b>{row['dribbling']}</b><br>
                                Défense: <b>{row['defending']}</b> | Physique: <b>{row['physic']}</b>
                            </div>
                        </div>
                        <div style="margin-top: 10px;">
                            <div style="background-color: #1A1A1A; padding: 4px; border-radius: 4px; font-size: 11px; font-weight: bold; color: #FFFFFF; border: 1px solid #444;">
                                🎯 {chaine_etiquettes}
                            </div>
                            <hr style="margin: 8px 0; border: 0; border-top: 1px solid #2D2D2D;">
                            <div style="font-size: 11px; font-weight: bold; text-align: center; line-height: 1.5;">
                                PRÉDICTION : {val_pred_r:,.0f} €<br>
                                REEL : {val_reel_r:,.0f} €<br>
                                <span style="color: {color_ec_r}; text-transform: uppercase;">SOUS COTÉ : {signe_ec_r}{ecart_r:,.0f} €</span>
                            </div>
                        </div>
                    </div>
                    """.replace(',', ' ')
                    
                    with cols_profils[count]:
                        st.markdown(html_remplacant, unsafe_allow_html=True)
                
                st.markdown("<h4 style='text-align: center; margin-top: 30px;'>🕸️ Comparaison des Profils</h4>", unsafe_allow_html=True)
                
                categories = ['Gen', 'Vitesse', 'Tir', 'Passe', 'Dribble', 'Défense', 'Physique']
                categories_fermées = categories + [categories[0]]
                
                ref_values = [ref['overall'], ref['pace'], ref['shooting'], ref['passing'], ref['dribbling'], ref['defending'], ref['physic']]
                ref_values_fermées = ref_values + [ref_values[0]]
                
                fig = go.Figure()
                
                fig.add_trace(go.Scatterpolar(
                    r=ref_values_fermées,
                    theta=categories_fermées,
                    fill='toself',
                    name=nom_complet,
                    line_color='#E63946',
                    fillcolor='rgba(230, 57, 70, 0.3)'
                ))
                
                for count, (idx_row, row) in enumerate(top_remplacants.iterrows()):
                    c_color = palette_couleurs[count]
                    rep_values = [row['overall'], row['pace'], row['shooting'], row['passing'], row['dribbling'], row['defending'], row['physic']]
                    rep_values_fermées = rep_values + [rep_values[0]]
                    
                    fig.add_trace(go.Scatterpolar(
                        r=rep_values_fermées,
                        theta=categories_fermées,
                        fill='none',
                        name=row.get('long_name', row[col_nom]),
                        line_color=c_color,
                        line_width=2
                    ))
                
                fig.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, gridcolor='#FFFFFF', linecolor='#FFFFFF', tickfont=dict(color='#A0A0A0'), range=[0, 100]),
                        angularaxis=dict(gridcolor='#FFFFFF', linecolor='#FFFFFF', tickfont=dict(color='#FFFFFF'))
                    ),
                    paper_bgcolor='#0F0F0F',
                    plot_bgcolor='#0F0F0F',
                    font=dict(color='#FFFFFF'),
                    margin=dict(l=40, r=40, t=30, b=30),
                    showlegend=True,
                    legend=dict(orientation="h", yanchor="top", y=-0.1, xanchor="center", x=0.5)
                )
                
                st.plotly_chart(fig, use_container_width=True)