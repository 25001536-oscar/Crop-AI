import os
import requests
import streamlit as st
from streamlit_js_eval import get_geolocation  # NUEVO

# API local o en docker
API_URL = os.getenv("API_URL", "http://host.docker.internal:8000/predict")

st.title("Demo – Detección de enfermedades en café")

# --- Estado inicial de coordenadas ---
if "latitude" not in st.session_state:
    st.session_state["latitude"] = 14.0
if "longitude" not in st.session_state:
    st.session_state["longitude"] = -90.0

# --- Sidebar: datos del agricultor ---
st.sidebar.header("Datos del agricultor")
farmer_name = st.sidebar.text_input("Nombre")
farmer_id = st.sidebar.text_input("ID / Código")
country = st.sidebar.text_input("País", "GTM")
location = st.sidebar.text_input("Ubicación (aldea, municipio)")
crop_size_ha = st.sidebar.number_input("Tamaño del cultivo (ha)", min_value=0.0, value=1.0)

st.sidebar.subheader("Ubicación del cultivo")

# Llamamos SIEMPRE a get_geolocation para que el navegador pida permisos
loc = get_geolocation()

# (Opcional) ver en pantalla qué está devolviendo mientras depuramos
# st.sidebar.write("DEBUG loc:", loc)

if st.sidebar.button("Obtener mi ubicación actual"):
    if loc and "coords" in loc:
        st.session_state["latitude"] = loc["coords"]["latitude"]
        st.session_state["longitude"] = loc["coords"]["longitude"]
        st.sidebar.success("Ubicación obtenida desde el navegador ✅")
    else:
        st.sidebar.warning(
            "Todavía no se pudo obtener la ubicación.\n\n"
            "👉 Acepta el permiso del navegador y vuelve a presionar el botón.\n"
            "👉 Asegúrate de abrir la app como http://localhost:8501."
        )

lat = st.sidebar.number_input("Latitud", value=float(st.session_state["latitude"]))
lon = st.sidebar.number_input("Longitud", value=float(st.session_state["longitude"]))

# Actualizar en session_state por si el usuario los modifica manualmente
st.session_state["latitude"] = lat
st.session_state["longitude"] = lon

# --- Carga de imagen ---
uploaded_file = st.file_uploader("Sube una imagen de hoja de café", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Imagen cargada")

# --- Botón de análisis (UN SOLO BOTÓN) ---
analyze_clicked = st.button("Analizar")

if analyze_clicked:
    if uploaded_file is None:
        st.warning("Primero sube una imagen.")
    else:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        data = {
            "farmer_name": farmer_name,
            "farmer_id": farmer_id,
            "country": country,
            "location": location,
            "crop_size_ha": crop_size_ha,
            "latitude": lat,
            "longitude": lon,
        }

        with st.spinner("Consultando API..."):
            resp = requests.post(API_URL, files=files, data=data)

        if resp.status_code == 200:
            result = resp.json()
            st.subheader("Resultado")
            st.write(result["message"])

            st.write("Probabilidades:")
            st.json(result["probabilities"])

            st.subheader("Productos recomendados")
            if result["products"]:
                for p in result["products"]:
                    st.markdown(f"**{p['producto']} ({p['codigo']})** – {p.get('pais', '')}")
                    if p.get("dosis_recomendada"):
                        st.write(p["dosis_recomendada"])
                    if p.get("categoria"):
                        st.caption(f"Categoría: {p['categoria']}")
                    st.write("---")
            else:
                st.info("No hay productos recomendados para esta enfermedad / contexto.")
        else:
            st.error(f"Error en API: {resp.status_code}")

