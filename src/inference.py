import os
import time

import keras
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import argparse


def predecir_desde_url(url, modelo, clases_nombres, etiqueta_real=None, carpeta_destino="outputs"):

    os.makedirs(carpeta_destino, exist_ok=True)
    try:
        # 1. Descargar la imagen usando User-Agent para evitar rechazos HTTP 403
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as respuesta:
            img_bytes = respuesta.read()

        # Guardar copia local de respaldo
        nombre_archivo = os.path.basename(url.split("?")[0]) or "imagen_descargada.jpg"
        if not os.path.splitext(nombre_archivo)[1]:
            nombre_archivo += ".jpg"
        ruta_local = os.path.join(carpeta_destino, nombre_archivo)
        with open(ruta_local, "wb") as f_out:
            f_out.write(img_bytes)

        # 2. Decodificar y preprocesar exactamente igual que en el entrenamiento (96x96, [-1, 1])
        img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
        img_resized = tf.image.resize(tf.cast(img, tf.float32), (IMG_SIZE, IMG_SIZE))
        img_prep = tf.keras.applications.mobilenet_v2.preprocess_input(img_resized)
        lote = tf.expand_dims(img_prep, axis=0)

        # 3. Inferencia con el modelo entrenado
        probs = modelo.predict(lote, verbose=0)[0]
        idx_pred = int(np.argmax(probs))
        clase_pred = clases_nombres[idx_pred]
        confianza = probs[idx_pred] * 100

        # 4. Visualización: fotografía descargada + predicción + distribución de confianza
        fig, ejes = plt.subplots(1, 2, figsize=(9.5, 3.6))

        ejes[0].imshow(img.numpy().astype("uint8"))
        if etiqueta_real is not None:
            es_correcto = (etiqueta_real.lower() == clase_pred.lower())
            color_titulo = "green" if es_correcto else "crimson"
            titulo_img = f"Real: {etiqueta_real} | Predicción: {clase_pred} ({confianza:.2f}%)"
        else:
            color_titulo = "#1f4e78"
            titulo_img = f"Predicción del modelo: {clase_pred.upper()} ({confianza:.2f}%)"

        ejes[0].set_title(titulo_img, fontsize=11, fontweight="bold", color=color_titulo)
        ejes[0].axis("off")

        colores_barras = ["#2E86AB" if i == idx_pred else "#B0BEC5" for i in range(len(clases_nombres))]
        ejes[1].barh(clases_nombres, probs * 100, color=colores_barras)
        ejes[1].set_xlim(0, 112)
        ejes[1].set_xlabel("Probabilidad (%)")
        ejes[1].set_title("Confianza por Clase")
        for i, v in enumerate(probs * 100):
            ejes[1].text(v + 1.5, i, f"{v:.1f}%", va="center", fontweight="bold" if i == idx_pred else "normal")

        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"No se pudo descargar o procesar la imagen desde '{url}'.\nDetalle del error: {e}")


def predecir_desde_ruta(ruta_imagen, modelo, clases_nombres, etiqueta_real=None, img_size=None):
    try:
        # Verificar que el archivo exista
        if not os.path.exists(ruta_imagen):
            raise FileNotFoundError(f"No se encontró el archivo en: {ruta_imagen}")

        # Detectar IMG_SIZE automáticamente del modelo si no se pasa como parámetro
        if img_size is None:
            img_size = modelo.input_shape[1]

        # 1. Leer los bytes de la imagen local
        img_bytes = tf.io.read_file(ruta_imagen)

        # 2. Decodificar y preprocesar exactamente igual que en el entrenamiento
        img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
        img_resized = tf.image.resize(tf.cast(img, tf.float32), (img_size, img_size))
        img_prep = tf.keras.applications.mobilenet_v2.preprocess_input(img_resized)
        lote = tf.expand_dims(img_prep, axis=0)

        # 3. Inferencia con el modelo entrenado
        probs = modelo.predict(lote, verbose=0)[0]
        idx_pred = int(np.argmax(probs))
        clase_pred = clases_nombres[idx_pred]
        confianza = probs[idx_pred] * 100

        # 4. Visualización: fotografía + predicción + distribución de confianza
        fig, ejes = plt.subplots(1, 2, figsize=(9.5, 3.6))

        ejes[0].imshow(img.numpy().astype("uint8"))
        if etiqueta_real is not None:
            es_correcto = (etiqueta_real.lower() == clase_pred.lower())
            color_titulo = "green" if es_correcto else "crimson"
            titulo_img = f"Real: {etiqueta_real} | Predicción: {clase_pred} ({confianza:.2f}%)"
        else:
            color_titulo = "#1f4e78"
            titulo_img = f"Predicción del modelo: {clase_pred.upper()} ({confianza:.2f}%)"

        ejes[0].set_title(titulo_img, fontsize=11, fontweight="bold", color=color_titulo)
        ejes[0].axis("off")

        colores_barras = ["#2E86AB" if i == idx_pred else "#B0BEC5" for i in range(len(clases_nombres))]
        ejes[1].barh(clases_nombres, probs * 100, color=colores_barras)
        ejes[1].set_xlim(0, 112)
        ejes[1].set_xlabel("Probabilidad (%)")
        ejes[1].set_title("Confianza por Clase")
        for i, v in enumerate(probs * 100):
            ejes[1].text(v + 1.5, i, f"{v:.1f}%", va="center", fontweight="bold" if i == idx_pred else "normal")

        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"No se pudo procesar la imagen desde '{ruta_imagen}'.\nDetalle del error: {e}")




if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Clasificar una imagen usando un modelo .keras")
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Ruta a la imagen de entrada (ej. examples/imagen.jpg)"
    )
    parser.add_argument(
        "--model", "-m",
        default=0,
        help="Numero del modelo fine-tuning (0), feature-extraction (1) (por defecto: 0)",
        choices=[0,1],
    )
    
    args = parser.parse_args()

    index_m = int(args.model)

    folder = "models/"
    models_path = ["cifar10_mobilenetv2_fine_tuning.keras", "cifar10_mobilenetv2_feature_extraction.keras"]
    
    model_fine = os.path.join(folder_path, models[index_m])
    modelo = keras.models.load_model(model_fine)
    print(f"Modelo cargado {modelo}")

    os.makedirs("outputs", exist_ok=True)
    predecir_desde_ruta(args.input, args.input)