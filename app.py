"""
App para el deploy del modelo de clasificación de imágenes
de Melanomas
"""

from tensorflow import keras
from keras.losses import BinaryCrossentropy
from keras.models import load_model
from keras.utils import load_img
import io

import streamlit as st
from PIL import Image
import time
from funcion import diagnosticar_melanoma, data_augmentation

img = Image.open("cancer_5991588.png")

# Titulo ICCMA Image Cancer Clasification Medic App
st.set_page_config(page_title="Image Cancer Clasification", page_icon=img)

# Cargar modelo sin compilar dado que es formato HD5 y no keras
@st.cache_resource
def cargar_modelo():
    modelo = load_model("mejor_modelo2_tfm.h5", compile=False)
    return modelo

# Uso del decorador cache_data para guardar la imágen en caché
@st.cache_data
def cargar_imagen(image_file):
    # retorna la imagen
    return Image.open(image_file)

# Asignando el modelo cargado
modelo_entrenado = cargar_modelo()

def main():
    #st.sidebar.header("Menú")
    # --- Estilo CSS para hacer el uploader más grande y cuadrado ---
    st.markdown(
    """
        <style>
    /* 1. Forzar altura al uploader y quitar márgenes inferiores */
    [data-testid="stFileUploaderDropzone"] {
        height: 250px;
        min-height: 250px;
    }
    
    /* 2. Ajustar la imagen para que sea idéntica en altura y sin espacios */
    [data-testid="stImage"] img {
        height: 250px;
        width: 100%;
        object-fit: cover;
        border-radius: 10px;
    }

    /* 3. Alinear el texto del uploader para que no se pierda al reducir altura */
    [data-testid="stFileUploaderDropzone"] > div {
        padding: 0px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    </style>
    """,
    unsafe_allow_html=True
)

    st.title('App Web para la Clasificación Binaria de Imágenes de Melanoma')

    st.subheader('Arrastra y Carga una imágen en formato "jpg", "png", "jpeg"')
    
# Carga del archivo
    col_carga, col_previa_analizar = st.columns(2)
    
    with col_carga:
        archivo_imagen = st.file_uploader('', type=['png', 'jpg', 'jpeg'], label_visibility="collapsed")
    
    img_a_mostrar = None
    with col_previa_analizar:
    
# Verificando si el archivo se carga primero
        #if archivo_imagen is not None:
        if archivo_imagen:
            img_a_mostrar = cargar_imagen(archivo_imagen)
            
            st.image(cargar_imagen(archivo_imagen), caption="Imagen a analizar", use_container_width=True)
        else:
            st.info("""
                   Carga primero una imágen, y luego haz clic abajo para iniciar el análisis y 
                   ver los resultados del diagnóstico, "ES IMPORTANTE" tener en cuenta que 
                   esta App es con fines educativos y de información, y su resultado en ningún 
                   momento reemplaza un diagnóstico médico, para un análisis exhaustivo 
                   y profesional "CONSULTE CON UN ESPECIALISTA EN EL TEMA"
                   """)
    
    #boton_deshabilitado = archivo_imagen is None
    if st.button('Haz clic aquí para iniciar el Análisis', disabled=(img_a_mostrar is None)):
        
        with st.spinner('Iniciando predicción, Espera un momento...'):
            time.sleep(1) # Simulación de carga
            #st.success('Iniciando predicción')
            prediccion = diagnosticar_melanoma(img_a_mostrar, modelo_entrenado, data_augmentation)
        
        # SALIDA
            st.divider()
            st.subheader("--- Resultado del Análisis ---")

# 2. Mostrando el Diagnóstico
            if prediccion["diagnostico"] == "MALIGNO":
                st.error(f"DIAGNÓSTICO: {prediccion['diagnostico']}")
            else:
                st.success(f"DIAGNÓSTICO: {prediccion['diagnostico']}")

    # 3. Mostramos métricas organizadas en columnas
            col1, col2 = st.columns(2)
            #with col1:
                #st.metric(label=f"Probabilidad de {prediccion["diagnostico"]}", 
                #value=f"{prediccion['probabilidad']:.4f}")
            col1.metric(f"Probabilidad de {prediccion['diagnostico']}", f"{prediccion['probabilidad']:.4f}")
            #with col2:
            #col2.metric(label="Consistencia del Modelo", 
                #value=f"{prediccion['consistencia']:.2f}%")
            col2.metric("Consistencia", f"{prediccion['consistencia']:.2f}%")
            st.caption("La consistencia indica la estabilidad de la predicción ante variaciones visuales")

    # 4. Información técnica adicional
            st.info(f"Umbral de seguridad aplicado (threshold): {prediccion['umbral']}")


if __name__ == '__main__':
    main()