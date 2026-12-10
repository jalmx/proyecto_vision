import os
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import argparse


def get_name(path_full):
    name = os.path.basename(path_full)
    return os.path.splitext(name)[0]

def predecir_desde_ruta(ruta_imagen, modelo, name_model, path_save="outputs"):
    clases_nombres = ["gato", "perro", "barco"]
    IMG_SIZE = 96

    try:
        if not os.path.exists(ruta_imagen):
            raise FileNotFoundError(f"No se encontró el archivo en: {ruta_imagen}")

        img_bytes = tf.io.read_file(ruta_imagen) # carga la imagen

        img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
        img_resized = tf.image.resize(tf.cast(img, tf.float32), (IMG_SIZE, IMG_SIZE))
        img_prep = tf.keras.applications.mobilenet_v2.preprocess_input(img_resized)
        lote = tf.expand_dims(img_prep, axis=0)

        
        t0 = time.time()
        probs = modelo.predict(lote, verbose=0)[0]
        
        tiempo = time.time() - t0

        idx_pred = int(np.argmax(probs))
        clase_pred = clases_nombres[idx_pred]
        confianza = probs[idx_pred] * 100

        _, ejes = plt.subplots(1, 2, figsize=(9.5, 3.6))

        ejes[0].imshow(img.numpy().astype("uint8"))
        
        color_titulo = "#1f4e78"
        titulo_img = f"Predicción del modelo: {clase_pred.upper()} ({confianza:.2f}%)\nLatencia: {tiempo:.2f}s\nNombre del modelo: {name_model}"

        ejes[0].set_title(titulo_img, fontsize=10, color=color_titulo)
        ejes[0].axis("off")

        colores_barras = ["#2E86AB" if i == idx_pred else "#B0BEC5" for i in range(len(clases_nombres))]
        ejes[1].barh(clases_nombres, probs * 100, color=colores_barras)
        ejes[1].set_xlim(0, 112)
        ejes[1].set_xlabel("Probabilidad (%)")
        ejes[1].set_title("Confianza por Clase")
        for i, v in enumerate(probs * 100):
            ejes[1].text(v + 1.5, i, f"{v:.1f}%", va="center", fontweight="bold" if i == idx_pred else "normal")

        plt.tight_layout()
        
        os.makedirs(path_save, exist_ok=True)

        name_file = os.path.join(os.getcwd(),path_save,get_name(ruta_imagen)+"_"+name_model.replace(".keras","")+".jpeg")
        plt.savefig(name_file,dpi=300, bbox_inches='tight')
        print("================= RESULTADOS ================= ")
        print(f"✅ Imagen guardada en: {name_file}")
        print(f"✅ Confianza: {confianza:.2f}%")
        print(f"Estado de Confianza : {"OK ✅" if confianza > 70 else "No aceptada! ❌"}")
        print(f"✅ Latencia: {tiempo:.2f}s")
        print(f"✅ Modelo utilizado: {name_model}")
        print("="*80) 

    except Exception as e:
        print("=================  ERROR ================= ")
        print(f"No se pudo procesar la imagen desde '{ruta_imagen}' ❌")
        print("Solo se soportan imágenes en formato JPEG, JPEG XL, PNG, GIF, BMP, WebP ❌")
        print(e)
        exit(1)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Clasificar una imagen en PERRO, GATO O BARCO")
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Ruta a la imagen de entrada (ej. examples/imagen.jpg)",
    )
    parser.add_argument(
        "--model", "-m",
        default="0",
        help="Numero del modelo fine-tuning (0), feature-extraction (1) (por defecto: 0)",
        choices=["0","1"],
    )

    args = parser.parse_args()
    index_m = int(args.model)

    folder = "models/"
    models_name = ["cifar10_mobilenetv2_fine_tuning.keras", "cifar10_mobilenetv2_feature_extraction.keras"]
    
    modelo_use = os.path.join(folder, models_name[index_m])

    if not os.path.exists(modelo_use):
        print(f"No se encuentra el modelo en: {modelo_use}")
        exit(1)

    modelo = tf.keras.models.load_model(modelo_use)
    print(f"Modelo cargado desde: {modelo_use} ✅")
        
    predecir_desde_ruta(args.input, modelo, name_model=models_name[index_m])
