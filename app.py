import streamlit as st
import requests
from dotenv import load_dotenv
import os 
import base64
import cv2
import numpy as np


load_dotenv(override=True)

API_URL = os.environ.get("API_URL")

st.set_page_config(page_title="Segmentation d'images", layout="centered")

st.title("Segmentation d'images")

st.markdown("Uploadez une image ci-dessous puis cliquez sur 'Envoyer' pour obtenir la segmentation depuis l'API.")

with st.form(key="predict_form"):
    uploaded_file = st.file_uploader("Sélectionnez une image", type=["jpg", "jpeg", "png", "bmp", "gif"])
    submitted = st.form_submit_button("Envoyer")


if submitted:
    if uploaded_file is None:
        st.warning("Veuillez sélectionner une image avant d'envoyer.")
    else:
        with st.spinner("Envoi de l'image à l'API..."):
            try:
                files = {"image": (
                                   uploaded_file.name,
                                   uploaded_file.getvalue(),
                                   uploaded_file.type)}
                
                
                
                resp = requests.post(API_URL, files=files)
                
                resp.raise_for_status()
                try:
                    data = resp.json()
                    print("API Response JSON:", "data")
                except ValueError:
                    st.error("Réponse invalide de l'API (JSON attendu).")
                    st.write(resp.text)
                else:
                    st.success("Réponse reçue")
                    st.json(data)
                    mask_base64 = data.get("mask")
                    mask_bytes = base64.b64decode(mask_base64)
                    npimage = np.frombuffer(mask_bytes, dtype=np.uint8)
                    mask = cv2.imdecode(npimage, cv2.IMREAD_GRAYSCALE)
                    palette = np.array([
                        [0, 0, 0],        # classe 0 - noir
                        [255, 0, 0],      # classe 1 - rouge
                        [0, 255, 0],      # classe 2 - vert
                        [0, 0, 255],      # classe 3 - bleu
                        [255, 255, 0],    # classe 4 - jaune
                        [255, 0, 255],    # classe 5 - magenta
                        [0, 255, 255],    # classe 6 - cyan
                        [255, 255, 255],  # classe 7 - blanc
                    ], dtype=np.uint8)

                    mask_color = palette[mask]
                    st.image(mask_color, caption="Masque de segmentation coloré")
                    # Affiche l'image envoyée (le résultat de segmentation dépend de l'API)
                    st.image(uploaded_file, caption="Image envoyée")
            except requests.exceptions.RequestException as e:
                st.error(f"Erreur lors de l'appel à l'API: {e}")
                
                
                
                


