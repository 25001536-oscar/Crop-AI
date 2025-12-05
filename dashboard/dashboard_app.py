from pathlib import Path
import pandas as pd
import streamlit as st

LOG_PATH = Path("/app/logs/predictions.csv")

st.title("Dashboard – Detecciones de enfermedades en café")

if not LOG_PATH.is_file():
    st.warning("Aún no hay registros en predictions.csv")
    st.stop()

df = pd.read_csv(LOG_PATH)

st.subheader("Resumen general")
st.metric("Total de análisis", len(df))

if "predicted_disease" in df.columns:
    counts = df["predicted_disease"].fillna("Sin enfermedad").value_counts()
    st.bar_chart(counts)

st.subheader("Mapa de detecciones")
if {"latitude", "longitude"}.issubset(df.columns):
    df_map = df.dropna(subset=["latitude", "longitude"])
    if not df_map.empty:
        st.map(df_map[["latitude", "longitude"]])
    else:
        st.info("No hay coordenadas registradas todavía.")

st.subheader("Productos más recomendados")
if "products" in df.columns:
    # products almacena códigos separados por ;
    exploded = df["products"].dropna().str.split(";", expand=True).stack().reset_index(drop=True)
    prod_counts = exploded.value_counts().head(10)
    st.bar_chart(prod_counts)

st.subheader("Top agricultores por potencial de compra")
if "farmer_name" in df.columns:
    farm_counts = df["farmer_name"].fillna("Desconocido").value_counts().head(10)
    st.table(farm_counts)
