import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="HeartCare AI | Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

    :root {
        --ink: #17243a;
        --muted: #64748b;
        --line: #dde7ef;
        --blue: #3159a6;
        --red: #c84255;
    }

    html, body, [class*="css"] {
        font-family: "DM Sans", sans-serif;
        color: var(--ink);
    }

    .stApp {
        background:
            radial-gradient(circle at 85% 0%, rgba(49, 89, 166, .08), transparent 24rem),
            linear-gradient(145deg, #f5f8fc 0%, #edf3f8 100%);
    }

    .block-container {
        max-width: 1120px;
        padding: 1.5rem 1.25rem 3.5rem;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(120deg, #18335e 0%, #24568a 68%, #3d738f 100%);
        padding: 2rem 2.2rem;
        border-radius: 20px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 18px 38px rgba(28, 58, 99, .16);
    }

    .hero::after {
        content: "";
        position: absolute;
        width: 180px;
        height: 180px;
        right: -55px;
        top: -85px;
        border: 28px solid rgba(255,255,255,.08);
        border-radius: 50%;
    }

    .hero h1 {
        color: #ffffff;
        font-family: "Manrope", sans-serif;
        font-size: 2.15rem;
        line-height: 1.1;
        font-weight: 800;
        margin: 0 0 .45rem 0;
    }

    .hero p {
        color: #edf5ff;
        font-size: .98rem;
        margin: 0;
    }

    .hero-meta {
        display: flex;
        gap: .55rem;
        margin-top: 1.15rem;
        flex-wrap: wrap;
    }

    .hero-pill {
        background: rgba(255,255,255,.12);
        border: 1px solid rgba(255,255,255,.18);
        border-radius: 999px;
        color: #ffffff;
        padding: .38rem .7rem;
        font-size: .78rem;
        font-weight: 700;
    }

    .section-heading {
        color: #17243a;
        font-family: "Manrope", sans-serif;
        font-size: 1.3rem;
        font-weight: 800;
        margin: .25rem 0 .2rem 0;
    }

    .section-subtitle {
        color: #64748b;
        font-size: .92rem;
        margin-bottom: 1rem;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255,255,255,.94);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.15rem 1.25rem 1.05rem;
        box-shadow: 0 8px 24px rgba(49, 72, 95, .055);
    }

    div[data-testid="stForm"] {
        background: transparent;
        border: none;
        padding: 0;
    }

    div[data-testid="stMarkdownContainer"] h4,
    div[data-testid="stMarkdownContainer"] h3,
    div[data-testid="stMarkdownContainer"] h2 {
        color: #17243a;
        font-family: "Manrope", sans-serif;
    }

    label, .stSelectbox label, .stNumberInput label {
        color: #2d3f56 !important;
        font-size: .88rem !important;
        font-weight: 700 !important;
    }

    input, [data-baseweb="select"] > div, [data-baseweb="input"] > div {
        color: #17243a !important;
        background-color: #fbfdff !important;
        border-color: #d8e3ec !important;
        border-radius: 10px !important;
    }

    [data-testid="stMetric"] {
        background: #f5f8fc;
        border: 1px solid #dde7ef;
        border-radius: 14px;
        padding: 14px 16px;
    }

    [data-testid="stMetricLabel"] {
        color: #52657a;
    }

    [data-testid="stMetricValue"] {
        color: #17243a;
    }

    .stButton > button {
        background: linear-gradient(100deg, #be3d50, #9d2e43);
        color: #ffffff;
        border: none;
        border-radius: 12px;
        padding: .78rem 1.2rem;
        font-size: 1rem;
        font-weight: 800;
        min-height: 3.15rem;
        width: 100%;
        box-shadow: 0 9px 18px rgba(190, 61, 80, .16);
        transition: .18s ease;
    }

    .stButton > button:hover {
        background: linear-gradient(100deg, #a93244, #88253a);
        color: #ffffff;
        border: none;
        transform: translateY(-1px);
        box-shadow: 0 11px 22px rgba(190, 61, 80, .22);
    }

    .result-positive {
        background: #fff4f4;
        border: 1px solid #f2cbce;
        border-left: 6px solid #c84255;
        border-radius: 16px;
        padding: 1.25rem;
        color: #842633;
    }

    .result-negative {
        background: #effaf4;
        border: 1px solid #bee4cf;
        border-left: 6px solid #27845a;
        border-radius: 16px;
        padding: 1.25rem;
        color: #19593d;
    }

    .result-positive h3, .result-negative h3 {
        margin: 0 0 .4rem 0;
    }

    .result-positive p, .result-negative p {
        margin: 0;
    }

    .small-note {
        color: #64748b;
        font-size: .82rem;
        line-height: 1.55;
        text-align: center;
        padding: .35rem 1rem 0;
    }

    [data-testid="stExpander"] {
        border: 1px solid #dde7ef;
        border-radius: 12px;
        color: #17243a;
    }

    footer, #MainMenu {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# LOAD SAVED MODEL AND PREPROCESSING OBJECTS
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("knn_heart.pkl")
    scaler = joblib.load("scaler.pkl")
    expected_columns = joblib.load("columns.pkl")
    if callable(expected_columns):
        expected_columns = expected_columns()
    if hasattr(expected_columns, "tolist"):
        expected_columns = expected_columns.tolist()
    return model, scaler, list(expected_columns)

try:
    model, scaler, expected_columns = load_artifacts()
except FileNotFoundError as error:
    st.error(
        f"Required model file not found: {error.filename}. "
        "Keep KNN_heart.pkl, scaler.pkl, and columns.pkl in the same folder as app.py."
    )
    st.stop()
except Exception as error:
    st.error(f"Could not load your model files. Details: {error}")
    st.stop()

# Exact feature order supplied by the user
FEATURE_COLUMNS = [
    "Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak",
    "Sex_M", "ChestPainType_ATA", "ChestPainType_NAP", "ChestPainType_TA",
    "RestingECG_Normal", "RestingECG_ST", "ExerciseAngina_Y",
    "ST_Slope_Flat", "ST_Slope_Up"
]
NUMERICAL_COLUMNS = ["Age", "RestingBP", "Cholesterol", "MaxHR"]

if expected_columns != FEATURE_COLUMNS:
    st.error(
        "The columns.pkl feature order does not match the 15 features supplied. "
        "Please check columns.pkl and the feature order used during training."
    )
    st.write("Loaded columns:", expected_columns)
    st.write("Expected columns:", FEATURE_COLUMNS)
    st.stop()

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>❤️ HeartCare AI</h1>
    <p>Heart disease prediction powered by a trained K-Nearest Neighbors model</p>
    <div class="hero-meta">
        <span class="hero-pill">KNN model</span>
        <span class="hero-pill">15 clinical features</span>
        <span class="hero-pill">Educational assessment</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# SIDEBAR INFORMATION
# ---------------------------------------------------------
with st.sidebar:
    st.title("❤️ HeartCare AI")
    st.markdown("---")
    st.subheader("About this application")
    st.write(
        "This educational application uses a trained K-Nearest Neighbors "
        "(KNN) model to demonstrate heart disease prediction from selected inputs."
    )
    st.markdown("---")
    st.caption("Model: K-Nearest Neighbors (KNN)")
    st.caption("Preprocessing: Saved feature scaler")
    st.caption("Input features: 15")
    st.markdown("---")
    st.warning(
        "This tool is for educational purposes only. It is not a medical "
        "device and must not be used for diagnosis or treatment decisions."
    )

# ---------------------------------------------------------
# PATIENT INPUT FORM
# ---------------------------------------------------------
left_intro, right_intro = st.columns([3.2, 1])
with left_intro:
    st.markdown('<div class="section-heading">Patient assessment</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Complete the clinical details below, then generate an estimate.</div>',
        unsafe_allow_html=True
    )
with right_intro:
    st.caption("All fields are required")

with st.form("heart_prediction_form"):
    with st.container(border=True):
        st.markdown("#### 1. Basic information")
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age (years)", min_value=1, max_value=120, value=45, step=1)
        with col2:
            sex = st.selectbox("Sex", ["M", "F"], help="M = Male, F = Female")
        with col3:
            chest_pain = st.selectbox(
                "Chest pain type",
                ["ATA", "NAP", "ASY", "TA"],
                help="ATA = Atypical Angina; NAP = Non-Anginal Pain; ASY = Asymptomatic; TA = Typical Angina"
            )

    with st.container(border=True):
        st.markdown("#### 2. Clinical measurements")
        col4, col5, col6 = st.columns(3)

        with col4:
            resting_bp = st.number_input(
                "Resting blood pressure (mmHg)",
                min_value=0, max_value=300, value=120, step=1
            )
        with col5:
            cholesterol = st.number_input(
                "Cholesterol (mm/dL)",
                min_value=0, max_value=1000, value=200, step=1
            )
        with col6:
            fasting_bs = st.selectbox(
                "Fasting blood sugar > 120 mg/dL",
                options=["No", "Yes"],
                help="No = 0, Yes = 1"
            )

        col7, col8, col9 = st.columns(3)

        with col7:
            resting_ecg = st.selectbox(
                "Resting ECG",
                ["Normal", "ST", "LVH"],
                help="Select the recorded resting ECG category."
            )
        with col8:
            max_hr = st.number_input(
                "Maximum heart rate",
                min_value=0, max_value=300, value=150, step=1
            )
        with col9:
            exercise_angina = st.selectbox(
                "Exercise-induced angina",
                ["No", "Yes"],
                help="No = N, Yes = Y"
            )

    with st.container(border=True):
        st.markdown("#### 3. Exercise and ST-segment")
        col10, col11 = st.columns(2)

        with col10:
            oldpeak = st.number_input(
                "Oldpeak",
                min_value=-10.0, max_value=20.0, value=0.0, step=0.1,
                help="ST depression induced by exercise relative to rest."
            )
        with col11:
            st_slope = st.selectbox(
                "ST slope",
                ["Up", "Flat", "Down"],
                help="Select the recorded ST slope category."
            )

    submitted = st.form_submit_button("Generate heart disease estimate", use_container_width=True)

# ---------------------------------------------------------
# BUILD MODEL INPUT IN EXACT TRAINING FEATURE ORDER
# ---------------------------------------------------------
if submitted:
    # One-hot encode categorical inputs to match the supplied X columns.
    input_data = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": 1 if fasting_bs == "Yes" else 0,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,

        "Sex_M": 1 if sex == "M" else 0,

        "ChestPainType_ATA": 1 if chest_pain == "ATA" else 0,
        "ChestPainType_NAP": 1 if chest_pain == "NAP" else 0,
        "ChestPainType_TA": 1 if chest_pain == "TA" else 0,

        "RestingECG_Normal": 1 if resting_ecg == "Normal" else 0,
        "RestingECG_ST": 1 if resting_ecg == "ST" else 0,

        "ExerciseAngina_Y": 1 if exercise_angina == "Yes" else 0,

        "ST_Slope_Flat": 1 if st_slope == "Flat" else 0,
        "ST_Slope_Up": 1 if st_slope == "Up" else 0
    }

    input_df = pd.DataFrame([input_data], columns=FEATURE_COLUMNS)

    # Check the model's expected feature order before prediction.
    if list(input_df.columns) != expected_columns:
        st.error("Input feature order does not match the saved model columns.")
        st.stop()

    # Apply the same fitted scaler used during model training.
    try:
        scaled_input = input_df.copy()
        scaled_input[NUMERICAL_COLUMNS] = scaler.transform(
            input_df[NUMERICAL_COLUMNS]
        )
        prediction = model.predict(scaled_input)[0]

        st.markdown("---")
        st.markdown('<div class="section-heading">Prediction Result</div>', unsafe_allow_html=True)

        result_col, detail_col = st.columns([1.1, 1])

        with result_col:
            if int(prediction) == 1:
                st.markdown("""
                <div class="result-positive">
                    <h3>⚠️ Model Prediction: Heart Disease</h3>
                    <p>The model classified this input as class 1.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="result-negative">
                    <h3>✅ Model Prediction: No Heart Disease</h3>
                    <p>The model classified this input as class 0.</p>
                </div>
                """, unsafe_allow_html=True)

        with detail_col:
            st.metric("Predicted Class", int(prediction))
            st.caption("0 = No Heart Disease | 1 = Heart Disease")

        # Display probability only if the saved estimator supports it.
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(scaled_input)[0]
            class_labels = list(model.classes_)
            probability_df = pd.DataFrame({
                "Class": [f"Class {label}" for label in class_labels],
                "Probability (%)": probabilities * 100
            })

            st.markdown("#### Model probability output")
            st.caption(
                "These are model-estimated class probabilities, not a clinical "
                "measure of an individual's actual risk."
            )

            fig = go.Figure(
                go.Bar(
                    x=probability_df["Class"],
                    y=probability_df["Probability (%)"],
                    text=[f"{value:.1f}%" for value in probability_df["Probability (%)"]],
                    textposition="outside",
                    marker=dict(color=["#2a9d70" if int(label) == 0 else "#d94b5b"
                                       for label in class_labels])
                )
            )
            fig.update_layout(
                yaxis_title="Model probability (%)",
                yaxis=dict(range=[0, 110]),
                xaxis_title="Predicted class",
                height=330,
                margin=dict(l=15, r=15, t=25, b=15),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#29445c")
            )
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("View submitted model input"):
            st.dataframe(input_df, use_container_width=True)

    except Exception as error:
        st.error(f"Prediction could not be completed: {error}")
        st.info(
            "Check that scaler.pkl was fitted on the same 15 features, in the "
            "same order, and that the model was trained using this scaler."
        )

# ---------------------------------------------------------
# FOOTER / DISCLAIMER
# ---------------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <p class="small-note">
    <b>Disclaimer:</b> HeartCare AI is an educational machine-learning
    demonstration. Predictions may be inaccurate and must not be used as
    a substitute for professional medical advice, diagnosis, or treatment.
    If you have health concerns, consult a qualified healthcare professional.
    </p>
    """,
    unsafe_allow_html=True
)
