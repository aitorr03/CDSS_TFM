import streamlit as st
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

# ----------------------------------------------------
# 1. Configuración de la página (Layout Profesional)
# ----------------------------------------------------
st.set_page_config(
    page_title="Sepsis EWS - Soporte a la Decisión Clínica",
    layout="wide",
    page_icon="🏥",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados para mejorar la estética
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .status-box {
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .critical {
        background-color: #fdf2f2;
        border-left: 5px solid #9b1c1c;
        color: #9b1c1c;
    }
    .safe {
        background-color: #f3faf7;
        border-left: 5px solid #046c4e;
        color: #046c4e;
    }
    .stButton>button {
        background-color: #1e3a8a;
        color: white;
        border-radius: 5px;
        border: none;
        padding: 0.5rem 1rem;
    }
    .stButton>button:hover {
        background-color: #1e40af;
        border: none;
    }
    </style>
    """, unsafe_allow_html=True)

# ----------------------------------------------------
# 2. Carga del Modelo y Configuración
# ----------------------------------------------------
@st.cache_resource
def cargar_recursos():
    try:
        paquete = joblib.load('modelo_sepsis_final.pkl')
        return paquete
    except Exception as e:
        return None

paquete = cargar_recursos()

if paquete:
    modelo = paquete['modelo']
    columnas_modelo = paquete['columnas']
    # Priorizamos el umbral de 0.407 identificado en el notebook de entrenamiento final
    umbral_optimo = 0.407 
    version = paquete.get('version_modelo', '3.0')
else:
    st.error("Error al cargar el modelo. Asegúrese de que 'modelo_sepsis_final.pkl' está en la carpeta 'Modelo/'.")
    st.stop()

# ----------------------------------------------------
# 3. Interfaz de Usuario (Estructurada y Sobria)
# ----------------------------------------------------
with st.sidebar:
    st.title("Panel de Control")
    st.markdown("---")
    
    st.header("Datos del Paciente")
    age = st.number_input("Edad (años)", 18, 120, 65)
    gender_map = {"Masculino": 1, "Femenino": 0}
    gender = gender_map[st.radio("Sexo Biológico", list(gender_map.keys()))]
    
    st.header("Antecedentes")
    charlson = st.slider("Índice de Charlson", 0, 20, 2, help="Comorbilidades del paciente")
    weight = st.number_input("Peso Actual (kg)", 30.0, 250.0, 75.0)
    
    st.markdown("---")
    st.caption(f"Versión del Modelo: {version}")
    st.caption(f"Umbral de Decisión: {umbral_optimo*100:.1f}%")

# Cuerpo Principal
st.title("Sepsis Early Warning System (EWS)")
st.markdown("""
    Sistema de apoyo a la decisión clínica para la monitorización continua y detección temprana de sepsis.
    *Basado en la normativa EU AI Act para sistemas de alto riesgo sanitario.*
""")

# Formulario de entrada dividido por sistemas
with st.container():
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Signos Vitales (Ventana 24h)")
        c1, c2 = st.columns(2)
        with c1:
            hr_max = st.number_input("FC Máxima (lpm)", 0.0, 250.0, 95.0)
            sbp_min = st.number_input("PAS Mínima (mmHg)", 0.0, 250.0, 105.0)
            dbp_min = st.number_input("PAD Mínima (mmHg)", 0.0, 200.0, 65.0)
        with c2:
            rr_max = st.number_input("FR Máxima (rpm)", 0.0, 80.0, 24.0)
            spo2_min = st.number_input("SpO2 Mínima (%)", 0.0, 100.0, 94.0)
            gcs_min = st.select_slider("Escala Glasgow (GCS)", options=list(range(3, 16)), value=15)
            map_min = (sbp_min + 2*dbp_min)/3

    with col2:
        st.subheader("Analítica de Laboratorio")
        c3, c4 = st.columns(2)
        with c3:
            creat_max = st.number_input("Creatinina Máx (mg/dL)", 0.0, 15.0, 1.2)
            bun_max = st.number_input("BUN Máx (mg/dL)", 0.0, 150.0, 20.0)
            platelets = st.number_input("Plaquetas Mín (K/uL)", 0.0, 1000.0, 180.0)
        with c4:
            wbc_max = st.number_input("Leucocitos Máx (K/uL)", 0.0, 100.0, 12.0)
            wbc_min = st.number_input("Leucocitos Mín (K/uL)", 0.0, 100.0, 9.0)
            urine_total = st.number_input("Diuresis Total (ml/24h)", 0.0, 6000.0, 1000.0)

    st.subheader("Pruebas Complementarias e Incertidumbre (MNAR)")
    st.caption("La ausencia de registros en esta sección será gestionada algorítmicamente mediante el modelo XGBoost.")
    col_mnar1, col_mnar2, col_mnar3, col_mnar4 = st.columns(4)
    with col_mnar1:
        lactate = st.number_input("Lactato Máx (mmol/L)", value=None, placeholder="Sin registro")
    with col_mnar2:
        po2 = st.number_input("PO2 Mín (mmHg)", value=None, placeholder="Sin registro")
    with col_mnar3:
        ph = st.number_input("pH Mín", value=None, placeholder="Sin registro")
    with col_mnar4:
        temp_max = st.number_input("Temp Máx (ºC)", 30.0, 45.0, 38.2)
        temp_min = st.number_input("Temp Mín (ºC)", 30.0, 45.0, 36.8)

# ----------------------------------------------------
# 4. Procesamiento e Inferencia
# ----------------------------------------------------
if st.button("EJECUTAR EVALUACIÓN CLÍNICA", type="primary", use_container_width=True):
    
    # Feature Engineering (Cálculos deterministas)
    shock_index = hr_max / sbp_min if sbp_min > 0 else 0
    dsi = hr_max / dbp_min if dbp_min > 0 else 0
    qsofa = int(sbp_min <= 100) + int(rr_max >= 22) + int(gcs_min < 15)
    temp_delta = temp_max - temp_min
    urine_kg = urine_total / weight if weight > 0 else 0
    bun_creat = bun_max / creat_max if creat_max > 0 else 0
    pp = sbp_min - dbp_min

    # Preparación del vector para XGBoost
    v_input = {
        'age': age, 'gender': gender, 'charlson_index': charlson,
        'heart_rate_max': hr_max, 'sbp_min': sbp_min, 'map_min': map_min,
        'dbp_min': dbp_min, 'resp_rate_max': rr_max, 'spo2_min': spo2_min,
        'gcs_min': gcs_min, 'wbc_max': wbc_max, 'wbc_min': wbc_min,
        'creatinine_max': creat_max, 'platelets_min': platelets, 'bun_max': bun_max,
        'lactate_max': lactate if lactate is not None else np.nan,
        'po2_min': po2 if po2 is not None else np.nan,
        'ph_min': ph if ph is not None else np.nan,
        'qsofa_score': qsofa, 'shock_index': shock_index,
        'diastolic_shock_index': dsi, 'pulse_pressure': pp,
        'bun_creatinine_ratio': bun_creat, 'urine_ml_kg': urine_kg,
        'temp_delta': temp_delta
    }

    df_inf = pd.DataFrame([v_input])[columnas_modelo]
    prob = modelo.predict_proba(df_inf)[0][1]

    # Resultados Visuales
    st.markdown("---")
    res_col_left, res_col_right = st.columns([1, 1.5])

    with res_col_left:
        st.subheader("Resultado de la Evaluación")
        if prob >= umbral_optimo:
            st.markdown(f"""
                <div class="status-box critical">
                    <h2 style='margin:0;'>🚨 ALERTA: RIESGO ALTO</h2>
                    <p>La probabilidad de sepsis ({prob*100:.1f}%) supera el umbral de seguridad ({umbral_optimo*100:.1f}%).</p>
                </div>
            """, unsafe_allow_html=True)
            st.warning("**Sugerencia:** Iniciar protocolo de sepsis, fluidoterapia y cultivos.")
        else:
            st.markdown(f"""
                <div class="status-box safe">
                    <h2 style='margin:0;'>✅ ESTADO ESTABLE</h2>
                    <p>Riesgo calculado: {prob*100:.1f}% (Umbral: {umbral_optimo*100:.1f}%).</p>
                </div>
            """, unsafe_allow_html=True)

        st.metric("Score qSOFA", f"{qsofa} / 3", delta="Riesgo clínico" if qsofa >= 2 else "Normal")

    with res_col_right:
        st.subheader("🔬 Interpretación Algorítmica (SHAP)")
        st.caption("Aportación de cada variable al riesgo (XAI)")
        
        explainer = shap.TreeExplainer(modelo)
        shap_values = explainer(df_inf)
        
        fig, ax = plt.subplots(figsize=(8, 4))
        shap.plots.waterfall(shap_values[0], max_display=7, show=False)
        plt.title("Factores de Riesgo Específicos")
        st.pyplot(fig)

    # Clinical Translation (La "chicha" para la memoria)
    st.markdown("### 💡 Observaciones Clínicas Inteligentes")
    top_features = pd.Series(shap_values.values[0], index=columnas_modelo).sort_values(ascending=False)
    
    obs = []
    if top_features.index[0] == 'temp_delta' and top_features.iloc[0] > 0:
        obs.append("La **inestabilidad térmica** es el principal factor de alerta en este momento.")
    if dsi > 1.0:
        obs.append("El **Índice de Choque Diastólico** elevado sugiere una vasodilatación incipiente.")
    if qsofa >= 2:
        obs.append("El paciente cumple criterios clínicos de **disfunción orgánica** (qSOFA ≥ 2).")
    
    if obs:
        for o in obs: st.write(f"• {o}")
    else:
        st.write("No se detectan precursores fisiopatológicos críticos predominantes.")
