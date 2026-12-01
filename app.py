"""NexoLocal · ¿Llegará el pedido a tiempo? — App de TB1 (Grupo 05). Ejecutar: streamlit run app.py"""
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

AQUI = Path(__file__).parent
RED, BLK = "#E4002B", "#222222"
st.set_page_config(page_title="NexoLocal · Riesgo de entrega tardía", page_icon="📦", layout="wide")
st.markdown(f"""<style>h1,h2,h3{{color:{BLK}}} .stButton>button{{background:{RED};color:white;border:0}}
.caja{{border-left:6px solid {RED};padding:.6rem 1rem;background:#f6f6f7;border-radius:4px}}</style>""", unsafe_allow_html=True)


@st.cache_resource
def cargar():
    return joblib.load(AQUI / "modelo_nexolocal.joblib"), json.load(open(AQUI / "metadata.json", encoding="utf-8"))


modelo, M = cargar()
T = M["metricas_test"]

ESCENARIOS = {  # nombre: (cliente, vendedor, categoría, plazo, precio, flete, peso g)
    "Personalizado": None,
    "Local · mismo estado, plazo holgado": ("SP", "SP", "health_beauty", 20, 80.0, 12.0, 800),
    "Interestatal larga distancia, plazo corto": ("BA", "SP", "furniture_decor", 8, 150.0, 45.0, 6000),
    "Interestatal media distancia": ("RJ", "SP", "sports_leisure", 15, 100.0, 25.0, 2000),
}

st.title("📦 NexoLocal: ¿llegará el pedido a tiempo?")
st.caption("TB1 · Metodología para Data Science (UPC) · Grupo 05 — Colqui, Saldivar, Núñez Del Arco, Tataje. "
           "Modelo entrenado con el dataset público Olist como análogo de NexoLocal.")

tab1, tab2 = st.tabs(["🔮 Predicción", "📊 Desempeño del modelo"])

with tab1:
    esc = st.selectbox("Escenario de ejemplo", list(ESCENARIOS))
    d = ESCENARIOS[esc] or ("SP", "SP", "health_beauty", int(M["medianas"]["dias_estimados"]), 100.0, 20.0, 1000)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Ruta y producto")
        ec = st.selectbox("Estado del cliente", M["estados_cliente"], index=M["estados_cliente"].index(d[0]))
        ev = st.selectbox("Estado del vendedor", M["estados_vendedor"], index=M["estados_vendedor"].index(d[1]))
        cat = st.selectbox("Categoría", M["categorias"], index=M["categorias"].index(d[2]))
        dias = st.slider("Plazo prometido (días)", 1, 60, int(d[3]))
        modo = st.radio("Distancia", ["Estimar por par de estados", "Ingresar km"], horizontal=True)
        km_man = st.number_input("Distancia (km)", 0.0, 4500.0, 500.0) if modo == "Ingresar km" else None
    with c2:
        st.subheader("Pedido")
        precio = st.number_input("Precio total", 0.0, 7000.0, float(d[4]))
        flete = st.number_input("Flete total", 0.0, 400.0, float(d[5]))
        peso = st.number_input("Peso total (g)", 0.0, 40000.0, float(d[6]))
        vol = st.number_input("Volumen total (cm³)", 0.0, 100000.0, 6000.0)
        n_items = st.number_input("Unidades", 1, 20, 1)
        n_sell = st.number_input("Vendedores distintos", 1, 5, 1)
    with c3:
        st.subheader("Pago y fecha")
        pago = st.selectbox("Método de pago", ["credit_card", "boleto", "debit_card", "voucher", "no_registrado"])
        cuotas = st.slider("Cuotas", 1, 24, 1)
        mes = st.slider("Mes de compra", 1, 12, 6)
        dia = st.selectbox("Día de la semana", list(range(7)), format_func=lambda i: ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"][i])

    # Misma transformación que en el entrenamiento (frecuencias aprendidas en train; 0 si no vista)
    par = f"{ec}|{ev}"
    km = km_man if km_man is not None else M["dist_mediana_par"].get(par, M["dist_mediana_global"])
    fila = {"distancia_km": km, "distancia_imputada": int(km_man is None), "mismo_estado": int(ec == ev),
            "categoria_freq": M["freq_categoria"].get(cat, 0.0), "customer_state_freq": M["freq_customer_state"].get(ec, 0.0),
            "seller_state_freq": M["freq_seller_state"].get(ev, 0.0), "Zona_Categoria_freq": M["freq_zona_categoria"].get(f"{ec}|{cat}", 0.0),
            "pago_total": precio + flete, "n_cuotas_max": cuotas, "mes_compra": mes, "dia_semana_compra": dia, "n_items": n_items,
            "n_sellers": n_sell, "precio_total": precio, "flete_total": flete, "dias_estimados": dias, "peso_total_g": peso, "volumen_total_cm3": vol}
    for p in ["boleto", "credit_card", "debit_card", "no_registrado", "voucher"]:
        fila[f"pago_{p}"] = int(pago == p)
    X = pd.DataFrame([fila])[M["features"]]
    prob = float(modelo.predict_proba(X)[0, 1])
    alto = prob >= M["umbral"]

    st.divider()
    k1, k2, k3 = st.columns(3)
    k1.metric("Probabilidad de entrega tardía", f"{prob:.1%}", f"{(prob / M['prevalencia_train']):.1f}× la tasa histórica de train", delta_color="off")
    k2.metric("Umbral de alerta", f"{M['umbral']:.1%}")
    k3.metric("Distancia usada", f"{km:,.0f} km")
    if alto:
        st.markdown(f"<div class='caja'><b style='color:{RED}'>⚠️ RIESGO ALTO</b> — el pedido supera el umbral de alerta. "
                    f"Sugerencia: ampliar el plazo prometido o priorizar su seguimiento.</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='caja'><b>✅ Riesgo normal</b> — por debajo del umbral de alerta.</div>", unsafe_allow_html=True)
    st.progress(min(prob / max(2 * M["umbral"], 1e-9), 1.0), text="Posición respecto al umbral (la barra llena = 2× el umbral)")
    st.caption("La alerta es de **priorización**: con este umbral se detecta la mayoría de los retrasos a costa de muchas falsas alarmas. "
               "No es una garantía por pedido.")

with tab2:
    a, b, c, e = st.columns(4)
    a.metric("ROC-AUC (test)", f"{T['roc_auc']:.3f}")
    b.metric("PR-AUC (test)", f"{T['pr_auc']:.3f}", f"azar = {T['prevalencia']:.3f}", delta_color="off")
    c.metric("Recall al umbral", f"{T['recall']:.0%}")
    e.metric("Precisión al umbral", f"{T['precision']:.0%}")
    st.markdown(f"**Modelo:** {M['modelo']} · validación cruzada temporal (4 ventanas) · calibración de Platt · test = may–ago 2018, usado una sola vez. "
                f"Con el 10% de pedidos de mayor riesgo se captura el **{T['top10']['recall']:.0%}** de los retrasos (lift {T['top10']['lift']:.1f}×).")
    st.image(str(AQUI / "figuras" / "06_evaluacion_test.png"), caption="Curva ROC, precisión–recall y matriz de confusión (test)")
    i1, i2 = st.columns(2)
    i1.image(str(AQUI / "figuras" / "07_calibracion_y_deciles.png"), caption="Calibración y tasa de retraso por decil de riesgo")
    i2.image(str(AQUI / "figuras" / "08_importancia_variables.png"), caption="Importancia por permutación")
    st.info("Honestidad del resultado: en test, una línea base que usa solo el plazo prometido tiene un PR-AUC mayor "
            f"({T['base_pr_auc']:.3f} vs {T['pr_auc']:.3f}) porque la relación plazo–retraso cambió entre periodos. "
            "El modelo debe reentrenarse con ventana móvil.")
