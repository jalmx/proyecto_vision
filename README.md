# Clasificador de Imágenes (Gato, Perro, Barco) con MobileNetV2

## Descripción del problema
Este sistema automatiza la clasificación visual de fotografías digitales en tres categorías específicas (**gato**, **perro** o **barco**) mediante aprendizaje por transferencia (*transfer learning*) sobre la arquitectura **MobileNetV2** (entrenada con un subconjunto de CIFAR-10). Permite evaluar el desempeño y la confianza de inferencia comparando dos estrategias de entrenamiento: ajuste fino (*fine-tuning*) y extracción de características (*feature extraction*).


## Requisitos de software y hardware

### Software
* **Sistema Operativo:** Linux, macOS o Windows (con soporte para Python 3.9 – 3.13).
* **Lenguaje:** Python 3.9 o superior.
* **Librerías principales:**
  * `tensorflow` / `keras` (procesamiento de tensores, preprocesamiento de MobileNetV2 y carga de modelos `.keras`)
  * `numpy` (operaciones numéricas y selección de clase mediante `argmax`)
  * `matplotlib` (generación del gráfico comparativo de resultados)

### Hardware
* **Mínimo (Inferencia en CPU):** Procesador x86_64 de 2 núcleos y 4 GB de RAM (suficiente para inferencia individual con imágenes redimensionadas a `96x96` píxeles).
* **Recomendado (Opcional):** GPU compatible con CUDA/ROCm si se desea acelerar la carga del entorno TensorFlow o escalar a lotes de imágenes más grandes.


## Pasos de instalación

1. **Clonar o descargar el repositorio** y asegurarse de mantener la estructura de carpetas esperada por el script:

   ```text
   proyecto/
   ├── src/inference.py
   ├── models/
   │   ├── cifar10_mobilenetv2_fine_tuning.keras
   │   └── cifar10_mobilenetv2_feature_extraction.keras
   ├── examples/
   │   └── imagen.jpg
   └── outputs/          # Se crea automáticamente al ejecutar

2. **Configuración del entorno**:

Se sugiere usar **UV**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/inference.py --input examples/imagen.jpg
```

## Formatos soportados

**Solo se soportan imágenes en formato JPEG, JPEG XL, PNG, GIF, BMP, WebP**

## Dependencias

**requirements.txt**

```text 
keras==3.15.1
numpy==2.4.6
matplotlib==3.10.0
tensorflow==2.21.0
```

## Modelos

El proyecto cuenta con 2 modelos

- **cifar10_mobilenetv2_fine_tuning.keras**: Tiene un accuracy de 0.9173
- **cifar10_mobilenetv2_feature_extraction.keras**: Tiene un accuracy de 0.8927


## Colab (fine-tuning)

Link del [colab de entrenamiento](https://colab.research.google.com/drive/1yadniFHir_eMIFgeHe0ikM-1fpyrzGju)