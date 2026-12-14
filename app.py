"""Dashboard de Churn - Telco Customer Churn
Ejecutar local:  streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

st.set_page_config(page_title="Dashboard de Churn | Telco", page_icon="📉", layout="wide")

BASE = Path(__file__).parent
RED, BLUE, GRAY = "#E45756", "#4C78A8", "#9AA0A6"
TENURE_ORDER = ["0-12 meses", "13-24 meses", "25-48 meses", "49-72 meses"]
RISK_ORDER = ["Bajo", "Medio", "Alto"]
RISK_COLORS = {"Bajo": "#54A24B", "Medio": "#F2B134", "Alto": RED}
REQUIRED = ["dashboard_data.csv", "feature_importance.csv", "test_predictions.csv",
            "model_metadata.json", "churn_model.joblib"]

missing = [f for f in REQUIRED if not (BASE / f).exists()]
if missing:
    st.error(f"Faltan archivos junto a app.py: {', '.join(missing)}. "
             "Cópialos desde la carpeta donde el notebook guardó los resultados.")
    st.stop()


# ------------------------------------------------------------------ carga
@st.cache_data
def load_data():
    df = pd.read_csv(BASE / "dashboard_data.csv")
    df["tenure_group"] = pd.Categorical(df["tenure_group"], categories=TENURE_ORDER, ordered=True)
    df["risk_level"] = pd.Categorical(df["risk_level"], categories=RISK_ORDER, ordered=True)
    imp = pd.read_csv(BASE / "feature_importance.csv")
    test = pd.read_csv(BASE / "test_predictions.csv")
    with open(BASE / "model_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    return df, imp, test, meta


@st.cache_resource
def load_model():
    return joblib.load(BASE / "churn_model.joblib")


df, importance, test_pred, meta = load_data()
model = load_model()
THRESHOLD = meta["threshold"]
GLOBAL_RATE = df["Churn"].mean() * 100

trained_sk = meta.get("versions", {}).get("scikit-learn")
if trained_sk and trained_sk != sklearn.__version__:
    st.warning(f"El modelo se entrenó con scikit-learn {trained_sk} y esta app usa {sklearn.__version__}. "
               "Ajusta `requirements.txt` para que coincidan.")

# ------------------------------------------------------------------ filtros
st.sidebar.header("Filtros")
f_contract = st.sidebar.multiselect("Tipo de contrato", sorted(df["Contract"].unique()),
                                    default=sorted(df["Contract"].unique()))
f_internet = st.sidebar.multiselect("Servicio de internet", sorted(df["InternetService"].unique()),
                                    default=sorted(df["InternetService"].unique()))
f_payment = st.sidebar.multiselect("Método de pago", sorted(df["PaymentMethod"].unique()),
                                   default=sorted(df["PaymentMethod"].unique()))
f_senior = st.sidebar.radio("Adulto mayor", ["Todos", "Yes", "No"], horizontal=True)
t_min, t_max = int(df["tenure"].min()), int(df["tenure"].max())
f_tenure = st.sidebar.slider("Antigüedad (meses)", t_min, t_max, (t_min, t_max))

d = df[df["Contract"].isin(f_contract) & df["InternetService"].isin(f_internet)
       & df["PaymentMethod"].isin(f_payment) & df["tenure"].between(*f_tenure)]
if f_senior != "Todos":
    d = d[d["SeniorCitizen"] == f_senior]

st.sidebar.caption(f"{len(d):,} de {len(df):,} clientes seleccionados")
st.sidebar.divider()
st.sidebar.caption(f"Modelo: **{meta['model_name']}**  \nUmbral de decisión: **{THRESHOLD:.2f}**")

# ------------------------------------------------------------------ encabezado
st.title("📉 Dashboard de Churn de Clientes")
st.caption("Telco Customer Churn · análisis de segmentos, desempeño del modelo y simulador de riesgo")

if d.empty:
    st.info("No hay clientes con los filtros seleccionados.")
    st.stop()

tab_res, tab_seg, tab_model, tab_risk, tab_sim = st.tabs(
    ["📊 Resumen", "🔍 Segmentos", "🤖 Modelo", "⚠️ Clientes en riesgo", "🧪 Simulador"])


def style(fig, h=380):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=50, b=10),
                      legend_title_text="")
    return fig


def churn_rate_bar(data, col, title):
    g = data.groupby(col, observed=True)["Churn"].agg(["mean", "count"]).reset_index()
    g["tasa"] = g["mean"] * 100
    fig = px.bar(g, x=col, y="tasa", text=g["tasa"].map("{:.1f}%".format), hover_data={"count": True, "tasa": ":.1f"},
                 color="tasa", color_continuous_scale="Reds", title=title)
    fig.add_hline(y=GLOBAL_RATE, line_dash="dash", line_color=GRAY,
                  annotation_text=f"Promedio global {GLOBAL_RATE:.1f}%", annotation_position="top left")
    fig.update_layout(coloraxis_showscale=False, yaxis_title="% churn", xaxis_title="")
    fig.update_traces(textposition="outside")
    return style(fig)


# ------------------------------------------------------------------ resumen
with tab_res:
    rate = d["Churn"].mean() * 100
    at_risk = d[d["churn_predicted"] == 1]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Clientes", f"{len(d):,}")
    c2.metric("Tasa de churn", f"{rate:.1f}%", f"{rate - GLOBAL_RATE:+.1f} pts vs global", delta_color="inverse")
    c3.metric("Cargo mensual promedio", f"${d['MonthlyCharges'].mean():.2f}")
    c4.metric("Clientes en riesgo alto", f"{(d['risk_level'] == 'Alto').sum():,}")
    c5.metric("Ingreso mensual en riesgo", f"${at_risk['MonthlyCharges'].sum():,.0f}",
              help="Suma del cargo mensual de los clientes que el modelo predice que abandonarán.")

    left, right = st.columns(2)
    with left:
        pie = d["Churn"].map({0: "Se queda", 1: "Abandona"}).value_counts().reset_index()
        pie.columns = ["Estado", "Clientes"]
        fig = px.pie(pie, names="Estado", values="Clientes", hole=0.55, title="Distribución de churn",
                     color="Estado", color_discrete_map={"Se queda": BLUE, "Abandona": RED})
        st.plotly_chart(style(fig), width="stretch")
    with right:
        rl = d["risk_level"].value_counts().reindex(RISK_ORDER).reset_index()
        rl.columns = ["Nivel de riesgo", "Clientes"]
        fig = px.bar(rl, x="Nivel de riesgo", y="Clientes", color="Nivel de riesgo", text="Clientes",
                     color_discrete_map=RISK_COLORS, title="Clientes por nivel de riesgo (según el modelo)")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig), width="stretch")

    st.plotly_chart(churn_rate_bar(d, "tenure_group", "Churn según la antigüedad del cliente"),
                    width="stretch")

# ------------------------------------------------------------------ segmentos
with tab_seg:
    a, b = st.columns(2)
    a.plotly_chart(churn_rate_bar(d, "Contract", "Churn por tipo de contrato"), width="stretch")
    b.plotly_chart(churn_rate_bar(d, "InternetService", "Churn por servicio de internet"), width="stretch")
    a.plotly_chart(churn_rate_bar(d, "PaymentMethod", "Churn por método de pago"), width="stretch")

    pivot = (d.pivot_table(index="Contract", columns="InternetService", values="Churn", aggfunc="mean") * 100).round(1)
    fig = px.imshow(pivot, text_auto=True, color_continuous_scale="Reds", aspect="auto",
                    title="% churn: contrato × servicio de internet")
    fig.update_layout(coloraxis_showscale=False)
    b.plotly_chart(style(fig), width="stretch")

    st.subheader("Explora cualquier variable")
    cat_cols = [c for c in meta["categorical_features"].keys()]
    sel = st.selectbox("Variable categórica", cat_cols, index=cat_cols.index("TechSupport") if "TechSupport" in cat_cols else 0)
    st.plotly_chart(churn_rate_bar(d, sel, f"Churn por {sel}"), width="stretch")

    st.subheader("Cargos mensuales")
    fig = px.histogram(d.assign(Estado=d["Churn"].map({0: "Se queda", 1: "Abandona"})), x="MonthlyCharges",
                       color="Estado", nbins=40, barmode="overlay", opacity=0.65,
                       color_discrete_map={"Se queda": BLUE, "Abandona": RED})
    fig.update_layout(xaxis_title="Cargo mensual ($)", yaxis_title="Clientes")
    st.plotly_chart(style(fig, 340), width="stretch")

# ------------------------------------------------------------------ modelo
with tab_model:
    tm = meta["test_metrics"]
    st.markdown(f"**Modelo seleccionado:** {meta['model_name']} · evaluado sobre el conjunto de prueba "
                "(datos que el modelo no vio al entrenar).")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("ROC-AUC", f"{tm['roc_auc']:.3f}")
    m2.metric("Recall", f"{tm['recall']:.3f}", help="De los clientes que realmente abandonan, cuántos detecta el modelo.")
    m3.metric("Precision", f"{tm['precision']:.3f}", help="De los clientes que el modelo marca como riesgo, cuántos abandonan de verdad.")
    m4.metric("F1", f"{tm['f1']:.3f}")
    m5.metric("Accuracy", f"{tm['accuracy']:.3f}")

    st.subheader("Prueba distintos umbrales de decisión")
    thr = st.slider("Umbral (probabilidad mínima para marcar a un cliente como 'abandona')",
                    0.05, 0.95, float(round(THRESHOLD, 2)), 0.01)
    y_true, proba = test_pred["churn_real"].values, test_pred["churn_probability"].values
    y_hat = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    k1, k2, k3 = st.columns(3)
    k1.metric("Precision", f"{prec:.3f}")
    k2.metric("Recall", f"{rec:.3f}")
    k3.metric("F1", f"{f1:.3f}")

    cm_col, roc_col = st.columns(2)
    cm = np.array([[tn, fp], [fn, tp]])
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", x=["Predice: se queda", "Predice: abandona"],
                    y=["Real: se queda", "Real: abandona"], title=f"Matriz de confusión (umbral {thr:.2f})")
    fig.update_layout(coloraxis_showscale=False)
    cm_col.plotly_chart(style(fig), width="stretch")

    fpr, tpr, _ = roc_curve(y_true, proba)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC = {roc_auc_score(y_true, proba):.3f}",
                             line=dict(color=BLUE, width=3)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Azar", line=dict(color=GRAY, dash="dash")))
    fig.add_trace(go.Scatter(x=[fp / (fp + tn)], y=[rec], mode="markers", name="Umbral actual",
                             marker=dict(color=RED, size=12)))
    fig.update_layout(title="Curva ROC", xaxis_title="Tasa de falsos positivos", yaxis_title="Tasa de verdaderos positivos")
    roc_col.plotly_chart(style(fig), width="stretch")

    st.subheader("Variables que más influyen en la predicción")
    top = importance.head(12).iloc[::-1]
    fig = px.bar(top, x="importancia", y="variable", orientation="h", color_discrete_sequence=[BLUE],
                 title="Importancia por permutación (caída del ROC-AUC al desordenar la variable)")
    fig.update_layout(xaxis_title="Importancia", yaxis_title="")
    st.plotly_chart(style(fig, 460), width="stretch")

# ------------------------------------------------------------------ clientes en riesgo
with tab_risk:
    st.markdown("Clientes ordenados por probabilidad de abandono. Las probabilidades se calcularon con validación cruzada "
                "(el modelo no había visto a cada cliente al predecirlo).")
    levels = st.multiselect("Nivel de riesgo", RISK_ORDER, default=["Alto"])
    view = (d[d["risk_level"].isin(levels)]
            .sort_values("churn_probability", ascending=False)
            [["customerID", "Contract", "tenure", "MonthlyCharges", "InternetService", "PaymentMethod",
              "churn_probability", "risk_level"]])
    st.caption(f"{len(view):,} clientes · ingreso mensual asociado: ${view['MonthlyCharges'].sum():,.0f}")
    st.dataframe(
        view, width="stretch", hide_index=True, height=480,
        column_config={
            "churn_probability": st.column_config.ProgressColumn("Prob. de churn", min_value=0, max_value=1, format="%.2f"),
            "MonthlyCharges": st.column_config.NumberColumn("Cargo mensual", format="$%.2f"),
            "tenure": "Antigüedad (meses)", "risk_level": "Riesgo",
        })
    st.download_button("⬇️ Descargar lista (CSV)", view.to_csv(index=False).encode("utf-8"),
                       file_name="clientes_en_riesgo.csv", mime="text/csv")

# ------------------------------------------------------------------ simulador
with tab_sim:
    st.markdown("Ingresa los datos de un cliente y el modelo estimará su probabilidad de abandono.")
    cats, nums = meta["categorical_features"], meta["numeric_features"]
    defaults = {"Contract": "Month-to-month", "InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}

    with st.form("simulador"):
        c1, c2, c3 = st.columns(3)
        values = {}
        cols = [c1, c2, c3]
        i = 0
        for name, opts in cats.items():
            idx = opts.index(defaults[name]) if name in defaults and defaults[name] in opts else 0
            values[name] = cols[i % 3].selectbox(name, opts, index=idx)
            i += 1
        values["tenure"] = c1.slider("tenure (meses)", int(nums["tenure"]["min"]), int(nums["tenure"]["max"]), 6)
        values["MonthlyCharges"] = c2.number_input("MonthlyCharges ($)", float(nums["MonthlyCharges"]["min"]),
                                                   float(nums["MonthlyCharges"]["max"]), 80.0, step=1.0)
        st.caption("TotalCharges se estima como antigüedad × cargo mensual.")
        submitted = st.form_submit_button("Calcular riesgo", type="primary")

    if submitted:
        values["TotalCharges"] = float(values["tenure"] * values["MonthlyCharges"])
        row = pd.DataFrame([values])[meta["feature_order"]]
        prob = float(model.predict_proba(row)[0, 1])
        label = "ALTO" if prob >= 0.6 else ("MEDIO" if prob >= 0.3 else "BAJO")

        g, t = st.columns([1, 1])
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Probabilidad de abandono"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": RED if prob >= THRESHOLD else BLUE},
                   "steps": [{"range": [0, 30], "color": "#DDEFD9"}, {"range": [30, 60], "color": "#FCEFC8"},
                             {"range": [60, 100], "color": "#F7D4D3"}],
                   "threshold": {"line": {"color": "black", "width": 3}, "value": THRESHOLD * 100}}))
        g.plotly_chart(style(fig, 320), width="stretch")
        with t:
            if prob >= THRESHOLD:
                st.error(f"El modelo predice que el cliente **ABANDONARÁ** (riesgo {label}).")
            else:
                st.success(f"El modelo predice que el cliente **SE QUEDARÁ** (riesgo {label}).")
            st.caption(f"La línea negra del medidor es el umbral de decisión del modelo ({THRESHOLD:.2f}).")
