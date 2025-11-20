
import os
import re
import unicodedata
import pickle
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Debe coincidir con el maxlen usado en el entrenamiento
MAXLEN = 50

def clean_text(text: str) -> str:
    """
    Limpieza básica de texto: minúsculas, quitar acentos, URLs,
    menciones, hashtags y caracteres no alfabéticos.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = unicodedata.normalize("NFD", text).encode("ascii", "ignore").decode("utf-8")
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@st.cache_resource
def load_artifacts():
    """
    Carga el mejor modelo disponible (.keras) junto con el tokenizer
    y el label encoder. Asume que los archivos están en el mismo directorio.
    """
    model_paths = [
        "best_model_emociones_emb_fase2.keras",
        "best_model_emociones_emb_fase1.keras",
        "modelo_emociones_fase1_final.keras",
    ]

    model = None
    loaded_path = None
    for p in model_paths:
        if os.path.exists(p):
            try:
                model = load_model(p)
                loaded_path = p
                break
            except Exception:
                continue

    if model is None:
        raise RuntimeError("No se encontró ningún archivo de modelo válido (.keras).")

    with open("tokenizer_emociones.pickle", "rb") as h:
        tokenizer = pickle.load(h)

    with open("label_encoder_emociones.pickle", "rb") as h:
        label_encoder = pickle.load(h)

    return model, tokenizer, label_encoder, loaded_path

def predecir_emocion(texto, model, tokenizer, label_encoder, maxlen=MAXLEN):
    """
    Aplica el mismo preprocesamiento que en entrenamiento, tokeniza,
    hace padding y devuelve emoción y probabilidad.
    """
    if not texto or not isinstance(texto, str):
        return "Texto inválido", 0.0

    texto_limpio = clean_text(texto)
    if not texto_limpio:
        return "Texto vacío después de limpiar", 0.0

    secuencia = tokenizer.texts_to_sequences([texto_limpio])
    padded_secuencia = pad_sequences(secuencia, maxlen=maxlen, padding="post", truncating="post")

    prediccion_prob = model.predict(padded_secuencia)
    etiqueta_idx = int(np.argmax(prediccion_prob[0]))
    probabilidad = float(np.max(prediccion_prob[0]))
    etiqueta_predicha = label_encoder.inverse_transform([etiqueta_idx])[0]

    return etiqueta_predicha, probabilidad

def main():
    st.title("Clasificación de Emociones en Textos (LSTM)")
    st.write(
        "Modelo LSTM entrenado para detectar emociones relacionadas con la salud mental en textos en español."
    )

    try:
        model, tokenizer, label_encoder, loaded_path = load_artifacts()
        st.success(f"Modelo cargado desde: {loaded_path}")
    except Exception as e:
        st.error(f"Error al cargar el modelo o artefactos: {e}")
        return

    texto_usuario = st.text_area(
        "Escribe aquí tu mensaje o autorreporte:",
        value="Me siento muy triste y sin ganas de hacer nada...",
        height=150,
    )

    if st.button("Predecir emoción"):
        emocion, prob = predecir_emocion(texto_usuario, model, tokenizer, label_encoder)
        if prob == 0.0 and "Texto" in emocion:
            st.warning(emocion)
        else:
            st.subheader("Resultado")
            st.write(f"**Emoción predicha:** {emocion}")
            st.write(f"**Probabilidad estimada:** {prob:.4f}")

            st.markdown(
                "Esta predicción se basa en un modelo LSTM entrenado sobre textos anotados con emociones "
                "relacionadas con la salud mental. El resultado debe interpretarse como apoyo a un análisis profesional, "
                "no como diagnóstico clínico."
            )

if __name__ == "__main__":
    main()
