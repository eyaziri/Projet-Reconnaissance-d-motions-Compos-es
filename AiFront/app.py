import streamlit as st
import torch
from PIL import Image
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import json
import io

# Import des modules personnalisés
from utils import ImageProcessor, ModelManager, get_emotion_description

# Configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EMOTION_CLASSES = [
    "Neutral", "Happy", "Sad", "Surprised", "Fearful", "Disgusted", "Angry",
    "Happily Surprised", "Happily Disgusted", "Sadly Fearful", "Sadly Angry",
    "Sadly Surprised", "Fearfully Angry", "Fearfully Surprised",
    "Disgustedly Surprised", "Disgustedly Angry", "Appalled", "Hatred", "Awed"
]

# Configuration de la page
st.set_page_config(
    page_title="FER-CE: Analyse d'Émotions Composées",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
<style>
    .main-header {
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #6B7280;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .model-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        border: 2px solid #3B82F6;
        box-shadow: 0 6px 10px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    .comparison-card {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        padding: 1.5rem;
        border-radius: 15px;
        border: 2px solid #0ea5e9;
        margin: 1rem 0;
    }
    .result-emotion {
        font-size: 2.2rem;
        font-weight: bold;
        color: #1E40AF;
        text-align: center;
        padding: 1rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #DBEAFE 0%, #BFDBFE 100%);
        margin: 1rem 0;
    }
    .confidence-badge {
        display: inline-block;
        padding: 0.6rem 1.2rem;
        border-radius: 25px;
        font-weight: bold;
        background: linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%);
        color: white;
        font-size: 1.1rem;
    }
    .agreement-badge {
        display: inline-block;
        padding: 0.6rem 1.2rem;
        border-radius: 25px;
        font-weight: bold;
        margin: 0.5rem;
    }
    .badge-agree {
        background: linear-gradient(135deg, #10B981 0%, #059669 100%);
        color: white;
    }
    .badge-disagree {
        background: linear-gradient(135deg, #EF4444 0%, #DC2626 100%);
        color: white;
    }
    .progress-container {
        background: #F3F4F6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.8rem 0;
    }
    .tab-button {
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Titre principal
st.markdown('<h1 class="main-header">🎭 FER-CE: Reconnaissance d\'Émotions Composées</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Analyse d\'expressions faciales complexes avec modèles Vision-Only et Vision-LLM</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Mode d'analyse
    analysis_mode = st.radio(
        "Mode d'analyse:",
        ["Vision-Only seul", "Vision-LLM seul", "Comparaison des deux modèles"],
        help="Choisissez quel(s) modèle(s) utiliser"
    )
    
    # Upload d'image
    st.header("📤 Image à analyser")
    uploaded_file = st.file_uploader(
        "Téléchargez une image avec un visage",
        type=['jpg', 'jpeg', 'png'],
        help="Formats supportés: JPG, JPEG, PNG"
    )
    
    if uploaded_file:
        # Aperçu de l'image
        uploaded_file.seek(0)
        image = Image.open(uploaded_file)
        st.image(image, caption="Image téléchargée", use_column_width=True)
        st.caption(f"Dimensions: {image.size[0]}x{image.size[1]} pixels")
    
    # Options d'affichage
    st.header("📊 Options de visualisation")
    
    if analysis_mode == "Comparaison des deux modèles":
        show_comparison_chart = st.checkbox("Graphique de comparaison", value=True)
        show_differences = st.checkbox("Analyse des différences", value=True)
    else:
        show_prob_chart = st.checkbox("Graphique des probabilités", value=True)
        show_top5 = st.checkbox("Afficher le top 5", value=True)
    
    # Bouton d'analyse
    st.markdown("---")
    analyze_btn = st.button(
        "🚀 Démarrer l'analyse",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None
    )
    
    # Information
    with st.expander("ℹ️ À propos des modèles"):
        st.markdown("""
        **Vision-Only:**
        - Modèle CNN traditionnel
        - Entraîné sur RAF-CE dataset
        - 19 classes d'émotions composées
        
        **Vision-LLM:**
        - Modèle multimodal vision-langage
        - Architecture fine-tunée
        - Capacités de raisonnement contextuel
        """)

# Chargement des modèles avec cache
@st.cache_resource
def load_models():
    """Charge les deux modèles"""
    model_manager = ModelManager(DEVICE)
    
    models = {}
    try:
        # Vision-Only
        vo_model, _ = model_manager.load_model_smart(
            "models/visionOnly.pth",
            "vision_only",
            len(EMOTION_CLASSES)
        )
        models['vision_only'] = vo_model
    except Exception as e:
        st.sidebar.error(f"❌ Vision-Only: {str(e)[:100]}")
        models['vision_only'] = None
    
    try:
        # Vision-LLM
        vllm_model, _ = model_manager.load_model_smart(
            "models/VisionLlm.pth",
            "vision_llm",
            len(EMOTION_CLASSES)
        )
        models['vision_llm'] = vllm_model
    except Exception as e:
        st.sidebar.error(f"❌ Vision-LLM: {str(e)[:100]}")
        models['vision_llm'] = None
    
    return models, model_manager

# Fonctions d'affichage
def display_single_model_result(model_name, result, processed_image):
    """Affiche les résultats d'un seul modèle"""
    emotion = EMOTION_CLASSES[result['prediction']]
    confidence = result['confidence']
    
    # Carte du modèle
    st.markdown(f'<div class="model-card">', unsafe_allow_html=True)
    
    # En-tête avec icône
    if model_name == "Vision-Only":
        st.markdown(f"### 🔬 {model_name}")
    else:
        st.markdown(f"### 💬 {model_name}")
    
    # Résultat principal
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown(f'<div class="result-emotion">{emotion}</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown(f'<div class="confidence-badge">Confiance: {confidence:.1%}</div>', unsafe_allow_html=True)
    
    # Description
    st.info(f"**Description:** {get_emotion_description(emotion)}")
    
    # Top 5 prédictions
    if 'show_top5' in st.session_state and st.session_state.show_top5:
        st.subheader("🏆 Top 5 des émotions détectées")
        
        top5_indices = result['top5_indices']
        top5_confidences = result['top5_confidences']
        
        for i, (idx, conf) in enumerate(zip(top5_indices, top5_confidences)):
            emotion_name = EMOTION_CLASSES[idx]
            
            # Barre de progression
            progress_html = f"""
            <div style="margin: 10px 0;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                    <span style="font-weight: bold;">{i+1}. {emotion_name}</span>
                    <span style="font-weight: bold; color: #1E40AF;">{conf:.1%}</span>
                </div>
                <div style="background: #E5E7EB; border-radius: 5px; height: 20px;">
                    <div style="width: {conf*100}%; background: linear-gradient(90deg, #3B82F6, #8B5CF6); 
                         height: 100%; border-radius: 5px;"></div>
                </div>
            </div>
            """
            st.markdown(progress_html, unsafe_allow_html=True)
    
    # Graphique des probabilités
    if 'show_prob_chart' in st.session_state and st.session_state.show_prob_chart:
        fig = create_probability_chart(result['probabilities'], EMOTION_CLASSES, model_name)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

def display_comparison_results(vo_result, vllm_result, processed_image):
    """Affiche la comparaison des deux modèles"""
    st.markdown('<div class="comparison-card">', unsafe_allow_html=True)
    st.markdown("### 🔄 Comparaison des modèles")
    
    vo_emotion = EMOTION_CLASSES[vo_result['prediction']]
    vllm_emotion = EMOTION_CLASSES[vllm_result['prediction']]
    vo_conf = vo_result['confidence']
    vllm_conf = vllm_result['confidence']
    
    # Métriques de comparaison
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Vision-Only", vo_emotion, f"{vo_conf:.1%}")
    
    with col2:
        st.metric("Vision-LLM", vllm_emotion, f"{vllm_conf:.1%}")
    
    with col3:
        conf_diff = abs(vo_conf - vllm_conf)
        st.metric("Différence", f"{conf_diff:.1%}")
    
    with col4:
        agreement = vo_emotion == vllm_emotion
        badge_class = "badge-agree" if agreement else "badge-disagree"
        badge_text = "✓ ACCORD" if agreement else "✗ DIVERGENT"
        st.markdown(f'<div class="agreement-badge {badge_class}">{badge_text}</div>', unsafe_allow_html=True)
    
    # Graphique de comparaison
    if 'show_comparison_chart' in st.session_state and st.session_state.show_comparison_chart:
        fig = create_comparison_chart(
            vo_result['probabilities'],
            vllm_result['probabilities'],
            EMOTION_CLASSES
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Analyse des différences
    if 'show_differences' in st.session_state and st.session_state.show_differences:
        st.markdown("#### 📊 Analyse détaillée des différences")
        
        # Calculer les différences
        diff_df = pd.DataFrame({
            'Émotion': EMOTION_CLASSES,
            'Vision-Only': vo_result['probabilities'],
            'Vision-LLM': vllm_result['probabilities'],
            'Différence': np.abs(vo_result['probabilities'] - vllm_result['probabilities'])
        })
        
        # Trier par différence
        diff_df = diff_df.sort_values('Différence', ascending=False)
        
        # Afficher les plus grandes différences
        col_diff1, col_diff2 = st.columns(2)
        
        with col_diff1:
            st.write("**Top 5 différences:**")
            for _, row in diff_df.head().iterrows():
                st.write(f"• **{row['Émotion']}**: VO={row['Vision-Only']:.1%}, VLLM={row['Vision-LLM']:.1%} (Δ={row['Différence']:.1%})")
        
        with col_diff2:
            st.write("**Statistiques:**")
            st.write(f"• Différence moyenne: {diff_df['Différence'].mean():.2%}")
            st.write(f"• Différence max: {diff_df['Différence'].max():.2%}")
            st.write(f"• Émotion la plus divergente: {diff_df.iloc[0]['Émotion']}")
    
    # Détails par modèle
    with st.expander("📋 Voir les détails par modèle"):
        col_det1, col_det2 = st.columns(2)
        
        with col_det1:
            st.markdown("**Vision-Only - Top 3:**")
            top3_vo = [(EMOTION_CLASSES[idx], conf) 
                      for idx, conf in zip(vo_result['top5_indices'][:3], vo_result['top5_confidences'][:3])]
            for emotion, conf in top3_vo:
                st.write(f"• {emotion}: {conf:.1%}")
        
        with col_det2:
            st.markdown("**Vision-LLM - Top 3:**")
            top3_vllm = [(EMOTION_CLASSES[idx], conf) 
                        for idx, conf in zip(vllm_result['top5_indices'][:3], vllm_result['top5_confidences'][:3])]
            for emotion, conf in top3_vllm:
                st.write(f"• {emotion}: {conf:.1%}")
    
    st.markdown('</div>', unsafe_allow_html=True)

# Fonctions de création de graphiques
def create_probability_chart(probabilities, classes, title):
    """Crée un graphique des probabilités"""
    # Limiter à 12 classes pour lisibilité
    if len(classes) > 12:
        # Prendre les 12 plus hautes probabilités
        top_indices = np.argsort(probabilities)[-12:][::-1]
        classes = [classes[i] for i in top_indices]
        probabilities = [probabilities[i] for i in top_indices]
    
    fig = go.Figure(data=[
        go.Bar(
            x=probabilities,
            y=classes,
            orientation='h',
            marker=dict(
                color=probabilities,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Probabilité")
            ),
            text=[f"{p:.1%}" for p in probabilities],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title=f"{title} - Distribution des probabilités",
        xaxis_title="Probabilité",
        yaxis_title="Émotion",
        height=400,
        margin=dict(l=10, r=10, t=40, b=10),
        template="plotly_white"
    )
    
    return fig

def create_comparison_chart(vo_probs, vllm_probs, classes):
    """Crée un graphique de comparaison"""
    # Limiter à 10 classes pour lisibilité
    if len(classes) > 10:
        # Prendre les 10 plus hautes probabilités moyennes
        avg_probs = (vo_probs + vllm_probs) / 2
        top_indices = np.argsort(avg_probs)[-10:][::-1]
        classes = [classes[i] for i in top_indices]
        vo_probs = [vo_probs[i] for i in top_indices]
        vllm_probs = [vllm_probs[i] for i in top_indices]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Vision-Only',
        x=classes,
        y=vo_probs,
        marker_color='#3B82F6',
        opacity=0.8
    ))
    
    fig.add_trace(go.Bar(
        name='Vision-LLM',
        x=classes,
        y=vllm_probs,
        marker_color='#8B5CF6',
        opacity=0.8
    ))
    
    fig.update_layout(
        title="Comparaison des distributions de probabilité",
        xaxis_title="Émotion",
        yaxis_title="Probabilité",
        barmode='group',
        height=500,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(tickangle=45),
        template="plotly_white",
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )
    
    return fig

# Fonction principale
def main():
    # Initialiser les états
    if 'show_prob_chart' not in st.session_state:
        st.session_state.show_prob_chart = True
    if 'show_top5' not in st.session_state:
        st.session_state.show_top5 = True
    if 'show_comparison_chart' not in st.session_state:
        st.session_state.show_comparison_chart = True
    if 'show_differences' not in st.session_state:
        st.session_state.show_differences = True
    
    # Mettre à jour les états selon les options
    if 'analysis_mode' in locals():
        if analysis_mode != "Comparaison des deux modèles":
            st.session_state.show_prob_chart = show_prob_chart
            st.session_state.show_top5 = show_top5
        else:
            st.session_state.show_comparison_chart = show_comparison_chart
            st.session_state.show_differences = show_differences
    
    # Charger les modèles une fois
    if 'models' not in st.session_state or 'model_manager' not in st.session_state:
        with st.spinner("Chargement des modèles..."):
            models, model_manager = load_models()
            st.session_state.models = models
            st.session_state.model_manager = model_manager
    else:
        models = st.session_state.models
        model_manager = st.session_state.model_manager
    
    # Vérifier quels modèles sont disponibles
    available_models = []
    if models.get('vision_only') is not None:
        available_models.append('Vision-Only')
    if models.get('vision_llm') is not None:
        available_models.append('Vision-LLM')
    
    if not available_models:
        st.error("❌ Aucun modèle n'a pu être chargé. Vérifiez les fichiers dans models/")
        return
    
    # Ajuster le mode d'analyse selon les modèles disponibles
    if analysis_mode == "Vision-Only seul" and 'Vision-Only' not in available_models:
        st.warning("⚠️ Vision-Only n'est pas disponible. Utilisation de Vision-LLM.")
        effective_mode = "Vision-LLM seul"
    elif analysis_mode == "Vision-LLM seul" and 'Vision-LLM' not in available_models:
        st.warning("⚠️ Vision-LLM n'est pas disponible. Utilisation de Vision-Only.")
        effective_mode = "Vision-Only seul"
    elif analysis_mode == "Comparaison des deux modèles" and len(available_models) < 2:
        st.warning(f"⚠️ Comparaison impossible. Seul {available_models[0]} est disponible.")
        effective_mode = f"{available_models[0]} seul"
    else:
        effective_mode = analysis_mode
    
    # Exécuter l'analyse
    if uploaded_file and analyze_btn:
        # Réinitialiser le curseur
        uploaded_file.seek(0)
        
        # Afficher l'image originale
        original_image = Image.open(uploaded_file)
        
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.image(original_image, caption="🖼️ Image originale", use_column_width=True)
        
        # Prétraitement
        with st.spinner("Prétraitement de l'image..."):
            uploaded_file.seek(0)
            processor = ImageProcessor()
            image_tensor, processed_image = processor.load_and_preprocess(uploaded_file)
        
        with col_img2:
            st.image(processed_image, caption="🔍 Après prétraitement", use_column_width=True)
        
        st.markdown("---")
        
        # Mode Vision-Only seul
        if effective_mode == "Vision-Only seul":
            st.markdown(f"## 🔬 Analyse avec Vision-Only")
            
            with st.spinner("Exécution de Vision-Only..."):
                vo_result = model_manager.predict(models['vision_only'], image_tensor)
            
            display_single_model_result("Vision-Only", vo_result, processed_image)
        
        # Mode Vision-LLM seul
        elif effective_mode == "Vision-LLM seul":
            st.markdown(f"## 💬 Analyse avec Vision-LLM")
            
            with st.spinner("Exécution de Vision-LLM..."):
                vllm_result = model_manager.predict(models['vision_llm'], image_tensor)
            
            display_single_model_result("Vision-LLM", vllm_result, processed_image)
        
        # Mode Comparaison
        elif effective_mode == "Comparaison des deux modèles":
            st.markdown(f"## 🔄 Comparaison Vision-Only vs Vision-LLM")
            
            # Exécuter les deux modèles en parallèle
            col_analysis1, col_analysis2 = st.columns(2)
            
            with col_analysis1:
                with st.spinner("Vision-Only..."):
                    vo_result = model_manager.predict(models['vision_only'], image_tensor)
            
            with col_analysis2:
                with st.spinner("Vision-LLM..."):
                    vllm_result = model_manager.predict(models['vision_llm'], image_tensor)
            
            # Afficher les résultats individuels
            col_res1, col_res2 = st.columns(2)
            
            with col_res1:
                display_single_model_result("Vision-Only", vo_result, processed_image)
            
            with col_res2:
                display_single_model_result("Vision-LLM", vllm_result, processed_image)
            
            # Afficher la comparaison
            display_comparison_results(vo_result, vllm_result, processed_image)
        
        # Rapport final
        st.markdown("---")
        st.markdown("## 📋 Rapport d'analyse")
        
        # Créer le rapport
        report = create_report(effective_mode, uploaded_file.name, original_image.size, 
                             processed_image.size, vo_result if 'vo_result' in locals() else None,
                             vllm_result if 'vllm_result' in locals() else None)
        
        # Afficher et permettre le téléchargement
        col_rep1, col_rep2 = st.columns([3, 1])
        
        with col_rep1:
            with st.expander("📄 Voir le rapport complet"):
                st.json(report, expanded=False)
        
        with col_rep2:
            report_json = json.dumps(report, indent=2, ensure_ascii=False)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            st.download_button(
                label="💾 Télécharger",
                data=report_json,
                file_name=f"fer_analysis_{timestamp}.json",
                mime="application/json",
                use_container_width=True
            )
        
        st.success("✅ Analyse terminée avec succès!")

def create_report(mode, filename, orig_size, proc_size, vo_result=None, vllm_result=None):
    """Crée un rapport d'analyse"""
    report = {
        "timestamp": datetime.now().isoformat(),
        "analysis_mode": mode,
        "image_info": {
            "filename": filename,
            "original_size": orig_size,
            "processed_size": proc_size
        },
        "results": {}
    }
    
    if vo_result is not None:
        report["results"]["vision_only"] = {
            "predicted_emotion": EMOTION_CLASSES[vo_result['prediction']],
            "confidence": float(vo_result['confidence']),
            "top_5_predictions": [
                {"emotion": EMOTION_CLASSES[idx], "probability": float(conf)}
                for idx, conf in zip(vo_result['top5_indices'], vo_result['top5_confidences'])
            ]
        }
    
    if vllm_result is not None:
        report["results"]["vision_llm"] = {
            "predicted_emotion": EMOTION_CLASSES[vllm_result['prediction']],
            "confidence": float(vllm_result['confidence']),
            "top_5_predictions": [
                {"emotion": EMOTION_CLASSES[idx], "probability": float(conf)}
                for idx, conf in zip(vllm_result['top5_indices'], vllm_result['top5_confidences'])
            ]
        }
    
    # Ajouter la comparaison si les deux résultats sont disponibles
    if vo_result is not None and vllm_result is not None:
        report["comparison"] = {
            "agreement": EMOTION_CLASSES[vo_result['prediction']] == EMOTION_CLASSES[vllm_result['prediction']],
            "confidence_difference": float(abs(vo_result['confidence'] - vllm_result['confidence']))
        }
    
    return report

if __name__ == "__main__":
    main()