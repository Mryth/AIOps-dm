import streamlit as st
import requests
from PIL import Image

# Config de la page
st.set_page_config(page_title="AIOps Dashboard", layout="centered")
st.title("👁️ AIOps Vision & NLP")

# URL de ton API Flask locale
API_URL = "http://127.0.0.1:5000"

# --- ONGLETS (Image vs Texte) ---
tab1, tab2 = st.tabs(["🖼️ Analyse d'Image (VGG16)", "💬 Génération de Texte (GPT-2)"])

with tab1:
    st.header("Classification d'Image")
    uploaded_file = st.file_uploader("Choisis une image...", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        # 1. Affichage de l'image
        image = Image.open(uploaded_file)
        st.image(image, caption='Image envoyée', use_container_width=True)
        
        if st.button("Analyser l'image 🚀"):
            with st.spinner('Le cerveau IA réfléchit...'):
                try:
                    # 2. Envoi à l'API Flask
                    files = {'image': uploaded_file.getvalue()}
                    response = requests.post(f"{API_URL}/predict-image", files=files)
                    
                    # 3. Affichage du résultat
                    if response.status_code == 200:
                        data = response.json()
                        col1, col2 = st.columns(2)
                        col1.metric("Objet Détecté", data['top_prediction'])
                        col1.metric("Confiance", f"{data['confidence']*100:.2f}%")
                        st.success(f"Résultat complet : {data}")
                    else:
                        st.error("Erreur côté serveur Flask.")
                        
                except requests.exceptions.ConnectionError:
                    st.error("⚠️ L'API Flask n'est pas connectée ! Lance 'python app.py' dans un autre terminal.")

with tab2:
    st.header("Génération de Texte")
    user_input = st.text_input("Ton prompt :", "The future of AI is")
    
    if st.button("Générer 📝"):
        with st.spinner('GPT-2 écrit...'):
            try:
                payload = {"text": user_input}
                response = requests.post(f"{API_URL}/generate-text", json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    st.text_area("Résultat :", data['generated_text'], height=150)
                else:
                    st.error("Erreur API.")
            except Exception as e:
                st.error(f"Erreur de connexion : {e}")

# Footer
st.markdown("---")
st.caption("Propulsé par Flask, TensorFlow & Streamlit")