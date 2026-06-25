import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
import plotly.express as px

_app_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _app_root)
os.chdir(_app_root)

from src.train_model import train_symptom_model, load_symptom_models, ALL_SYMPTOMS, LAB_TESTS, RISK_DESCRIPTIONS
from src.train_nubira import train_nubira, load_nubira
from src.predict import predict_symptom, predict_nubira, get_lab_recommendations

SYMPTOM_CATEGORIES = {
    "😷 General": ["chills", "fever", "high_fever", "mild_fever", "fatigue", "malaise",
                    "sweating", "dehydration", "weight_loss", "weight_gain"],
    "🫁 Respiratory": ["cough", "breathlessness", "congestion", "runny_nose",
                        "continuous_sneezing", "phlegm", "blood_in_sputum",
                        "mucoid_sputum", "rusty_sputum", "throat_irritation",
                        "patches_in_throat", "loss_of_smell"],
    "🧠 Neurological": ["headache", "dizziness", "loss_of_balance", "unsteadiness",
                          "spinning_movements", "slurred_speech", "coma",
                          "altered_sensorium", "lack_of_concentration",
                          "irritability", "restlessness", "anxiety", "depression",
                          "mood_swings", "weakness_of_one_body_side",
                          "weakness_in_limbs", "movement_stiffness"],
    "🫃 Gastrointestinal": ["nausea", "vomiting", "diarrhoea", "abdominal_pain",
                              "stomach_pain", "belly_pain", "acidity", "indigestion",
                              "constipation", "passage_of_gases", "stomach_bleeding",
                              "distention_of_abdomen", "bloody_stool",
                              "loss_of_appetite", "increased_appetite",
                              "excessive_hunger", "irregular_sugar_level"],
    "🩸 Cardiovascular": ["chest_pain", "palpitations", "fast_heart_rate",
                           "cold_hands_and_feets", "swollen_legs",
                           "swollen_blood_vessels", "prominent_veins_on_calf"],
    "🦴 Musculoskeletal": ["joint_pain", "back_pain", "neck_pain", "knee_pain",
                            "hip_joint_pain", "muscle_pain", "muscle_wasting",
                            "muscle_weakness", "swelling_joints", "cramps",
                            "painful_walking", "pain_during_bowel_movements",
                            "pain_in_anal_region"],
    "👁️ Eyes/Ears": ["redness_of_eyes", "yellowing_of_eyes", "pain_behind_the_eyes",
                       "watering_from_eyes", "blurred_and_distorted_vision",
                       "visual_disturbances"],
    "🩻 Skin": ["skin_rash", "itching", "nodal_skin_eruptions", "yellowish_skin",
                 "skin_peeling", "silver_like_dusting", "blister", "blackheads",
                 "pus_filled_pimples", "scurring", "yellow_crust_ooze",
                 "red_sore_around_nose", "red_spots_over_body", "bruising",
                 "inflammatory_nails", "brittle_nails", "small_dents_in_nails",
                 "dischromic_patches", "internal_itching"],
    "🚰 Urinary": ["burning_micturition", "foul_smell_of_urine", "yellow_urine",
                    "dark_urine", "polyuria", "continuous_feel_of_urine",
                    "spotting_urination", "bladder_discomfort",
                    "irritation_in_anus"],
    "🧬 Specific Signs": ["sunken_eyes", "puffy_face_and_eyes", "swelled_lymph_nodes",
                           "swelling_of_stomach", "swollen_extremeties",
                           "fluid_overload", "toxic_look_typhos",
                           "acute_liver_failure", "enlarged_thyroid",
                           "stiff_neck", "obesity",
                           "drying_and_tingling_lips", "ulcers_on_tongue",
                           "family_history", "extra_marital_contacts",
                           "history_of_alcohol_consumption",
                           "receiving_blood_transfusion",
                           "receiving_unsterile_injections"],
}

st.set_page_config(page_title="EthioHealth-AI", page_icon="🏥", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
    .main-header { text-align: center; padding: 1rem; }
    .risk-low { color: #28a745; font-weight: bold; font-size: 1.2em; }
    .risk-medium { color: #ffc107; font-weight: bold; font-size: 1.2em; }
    .risk-high { color: #dc3545; font-weight: bold; font-size: 1.2em; }
    .metric-card {
        background: #f8f9fa; border-radius: 10px; padding: 1rem;
        text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stApp { background-color: #f0f2f6; }
</style>
""", unsafe_allow_html=True)

if "symptom_models" not in st.session_state:
    st.session_state.symptom_models = None
if "nubira_models" not in st.session_state:
    st.session_state.nubira_models = None
if "symptom_loaded" not in st.session_state:
    st.session_state.symptom_loaded = False
if "nubira_loaded" not in st.session_state:
    st.session_state.nubira_loaded = False


def load_all_models():
    if not st.session_state.symptom_loaded:
        models = load_symptom_models()
        if not models or "rf_disease_model" not in models:
            with st.spinner("Training Symptom-Disease model (Kaggle dataset)..."):
                train_symptom_model()
                models = load_symptom_models()
        st.session_state.symptom_models = models
        st.session_state.symptom_loaded = True

    if not st.session_state.nubira_loaded:
        models = load_nubira()
        if not models or "nubira_rf" not in models:
            with st.spinner("Training Nubira Hospital model..."):
                train_nubira()
                models = load_nubira()
        st.session_state.nubira_models = models
        st.session_state.nubira_loaded = True


def main():
    st.markdown("<h1 class='main-header'>🏥 EthioHealth-AI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #666;'>"
                "Clinical Decision Support System — Disease Prediction, "
                "Risk Assessment & Lab Test Recommendation</p>", unsafe_allow_html=True)

    if not st.session_state.symptom_loaded and not st.session_state.nubira_loaded:
        with st.spinner("Loading all models..."):
            load_all_models()

    with st.sidebar:
        st.image("https://img.icons8.com/color/96/ethiopia.png", width=80)
        st.markdown("## EthioHealth-AI")
        st.markdown("---")

        dataset = st.radio(
            "Select Dataset",
            ["🏥 Nubira Hospital", "🦠 Symptom-Disease (Kaggle)"],
            index=0,
        )

        # st.markdown("---")
        # st.markdown("### Model Status")
        # if st.session_state.symptom_loaded:
        #     st.success("✅ Symptom model ready")
        # else:
        #     st.warning("⚠️ Symptom model not loaded")
        # if st.session_state.nubira_loaded:
        #     st.success("✅ Nubira model ready")
        # else:
        #     st.warning("⚠️ Nubira model not loaded")

        # if st.button("🔄 Retrain All Models"):
        #     st.session_state.symptom_loaded = False
        #     st.session_state.nubira_loaded = False
        #     load_all_models()
        #     st.rerun()

        # st.markdown("---")
        # st.markdown("*For healthcare professionals*")
        # st.markdown("*v1.0.0*")

    if "Nubira" in dataset:
        show_nubira_assessment()
    else:
        show_symptom_assessment()


def show_nubira_assessment():
    st.header("🏥 Nubira Hospital — Clinical Assessment")

    if not st.session_state.nubira_loaded:
        st.warning("Nubira model not loaded.")
        return

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("👤 Patient Vitals")
        age = st.slider("Age", 0, 120, 45)
        sex = st.selectbox("Sex", ["Female", "Male"])
        temperature = st.slider("Temperature (°C)", 34.0, 42.0, 36.5, 0.1)
        pulse = st.slider("Pulse (bpm)", 30, 200, 80)
        bmi = st.slider("BMI", 10.0, 50.0, 24.0, 0.1)
        oxygen_saturation = st.slider("Oxygen Saturation (%)", 50, 100, 97)
        bp_sys = st.slider("Systolic BP (mmHg)", 60, 250, 120)
        bp_dia = st.slider("Diastolic BP (mmHg)", 30, 150, 80)

    with col2:
        st.subheader("📝 Clinical Notes")
        chief_complaint = st.text_area(
            "Chief Complaint",
            placeholder="Describe the patient's main complaint...",
            height=120,
        )
        st.caption("e.g. Abdominal pain of 3 days duration, Fever and cough, Chest pain with shortness of breath")
        st.markdown("### 📋 Diagnosis Info")
        st.info(
            "The Nubira model predicts from patient vitals and chief complaint. "
            "It is trained on real clinical data from Nubira Hospital."
        )

    st.markdown("---")
    if st.button("🔍 Predict Diagnosis", type="primary", use_container_width=True):
        patient_data = {
            "age": age, "sex": 1 if sex == "Male" else 0,
            "temperature": temperature, "pulse": pulse, "bmi": bmi,
            "oxygen_saturation": oxygen_saturation,
            "blood_pressure_systolic": bp_sys,
            "blood_pressure_diastolic": bp_dia,
            "chief_complaint": chief_complaint,
        }
        with st.spinner("Analyzing patient data..."):
            result = predict_nubira(st.session_state.nubira_models, patient_data)
        display_nubira_result(result, patient_data)


def display_nubira_result(result, patient_data):
    st.markdown("## 📊 Assessment Results")
    st.markdown("---")

    risk = result.get("risk_level", "Low")
    risk_class = f"risk-{risk.lower()}" if risk in ["Low", "Medium", "High"] else ""

    res_col1, res_col2 = st.columns(2)
    with res_col1:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("🦠 Predicted Diagnosis", result.get("disease", "N/A"))
        st.markdown(f"**Confidence:** {result.get('disease_confidence', 0)}%")
        st.progress(result.get("disease_confidence", 0) / 100)
        st.markdown("</div>", unsafe_allow_html=True)

    with res_col2:
        bg_color = {"Low": "#d4edda", "Medium": "#fff3cd", "High": "#f8d7da"}
        st.markdown(
            f"<div class='metric-card' style='background: {bg_color.get(risk, '#f8f9fa')}'>",
            unsafe_allow_html=True)
        st.markdown(f"<span class='{risk_class}'>⚠️ Risk Level: {risk}</span>",
                    unsafe_allow_html=True)
        st.markdown(f"*{result.get('risk_description', '')}*")
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("📋 Patient Data Summary"):
        cols = st.columns(4)
        metrics = [
            ("Age", patient_data.get("age", "-")),
            ("Sex", "Male" if patient_data.get("sex") == 1 else "Female"),
            ("Temperature", f"{patient_data.get('temperature', '-')} °C"),
            ("Pulse", f"{patient_data.get('pulse', '-')} bpm"),
            ("BMI", patient_data.get("bmi", "-")),
            ("O2 Sat", f"{patient_data.get('oxygen_saturation', '-')}%"),
            ("BP", f"{patient_data.get('blood_pressure_systolic', '-')}/{patient_data.get('blood_pressure_diastolic', '-')}"),
        ]
        for i, (label, value) in enumerate(metrics):
            cols[i % 4].metric(label, value)
        complaint = patient_data.get("chief_complaint", "")
        if complaint:
            st.markdown(f"**Chief Complaint:** {complaint}")

    info = st.session_state.nubira_models.get("nubira_info", {})
    diags = info.get("diagnosis_classes", [])
    if diags:
        with st.expander("🏥 About Nubira Model"):
            st.markdown(f"**Trained on:** {len(diags)} diagnosis classes from Nubira Hospital")
            st.markdown(f"**Features:** Age, Sex, Temperature, Pulse, BMI, O₂ Sat, BP, Chief Complaint")


def show_symptom_assessment():
    st.header("📋 Symptom-Based Assessment")

    if not st.session_state.symptom_loaded:
        st.warning("Symptom model not loaded.")
        return

    vitals_col, symptoms_col = st.columns([1, 2])

    with vitals_col:
        st.subheader("👤 Patient Vitals")
        age = st.slider("Age", 1, 100, 35, key="sym_age")
        bmi = st.slider("BMI", 12.0, 50.0, 24.5, 0.1, key="sym_bmi")
        systolic_bp = st.slider("Systolic BP (mmHg)", 80, 220, 120, key="sym_sys")
        diastolic_bp = st.slider("Diastolic BP (mmHg)", 50, 140, 80, key="sym_dia")
        blood_sugar = st.slider("Blood Sugar (mg/dL)", 60, 400, 95, key="sym_bs")
        hemoglobin = st.slider("Hemoglobin (g/dL)", 5.0, 18.0, 14.0, 0.1, key="sym_hgb")

        with st.expander("📊 Additional Risk Factors"):
            sex = st.selectbox("Sex", ["Female", "Male"], key="sym_sex")
            glucose = st.number_input("Glucose (for diabetes risk)", 60, 400, 95, key="sym_glu")
            chol = st.number_input("Cholesterol (for heart risk)", 100, 600, 200, key="sym_chol")

    with symptoms_col:
        st.subheader("🩺 Select Symptoms")
        col_sh, col_us = st.columns([3, 1])
        with col_sh:
            st.caption("Check all symptoms the patient is experiencing")
        with col_us:
            if st.button("✕ Unselect All", key="unsel_symptoms"):
                st.session_state.sym_reset = st.session_state.get("sym_reset", 0) + 1

        sym_reset = st.session_state.get("sym_reset", 0)
        symptom_input = {}
        for category, syms in SYMPTOM_CATEGORIES.items():
            with st.expander(category, expanded=(category == "😷 General")):
                cols = st.columns(3)
                for i, sym in enumerate(syms):
                    if sym in ALL_SYMPTOMS:
                        display = sym.replace("_", " ").title()
                        symptom_input[sym] = cols[i % 3].checkbox(
                            display, key=f"sym_{sym}_{sym_reset}"
                        )

        with st.expander("➕ Custom Symptoms"):
            custom_text = st.text_input(
                "Type extra symptoms (comma-separated):",
                key=f"custom_sym_{sym_reset}",
                placeholder="e.g. back_pain, leg_swelling",
            )
            if custom_text:
                for term in custom_text.split(","):
                    term = term.strip().lower().replace(" ", "_")
                    if term:
                        symptom_input[term] = 1

    st.markdown("---")
    if st.button("🔍 Predict Diagnosis", type="primary", use_container_width=True):
        patient_data = {
            "age": age, "systolic_bp": systolic_bp, "diastolic_bp": diastolic_bp,
            "bmi": bmi, "blood_sugar": blood_sugar, "hemoglobin": hemoglobin,
            "sex": 1 if sex == "Male" else 0,
            "Glucose": glucose, "chol": chol,
        }
        for sym in ALL_SYMPTOMS:
            patient_data[sym] = 1 if symptom_input.get(sym) else 0
        for sym in symptom_input:
            if sym not in ALL_SYMPTOMS:
                patient_data[sym] = symptom_input[sym]

        with st.spinner("Analyzing patient data..."):
            result = predict_symptom(st.session_state.symptom_models, patient_data)
        display_symptom_result(result, patient_data)


def display_symptom_result(result, patient_data):
    st.markdown("## 📊 Assessment Results")
    st.markdown("---")

    risk = result.get("risk_level", "Low")
    risk_class = f"risk-{risk.lower()}" if risk in ["Low", "Medium", "High"] else ""

    res_col1, res_col2, res_col3 = st.columns(3)
    with res_col1:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.metric("🦠 Predicted Disease", result.get("disease", "N/A"))
        conf = result.get("disease_confidence", 0)
        st.markdown(f"**Confidence:** {conf}%")
        st.progress(conf / 100)
        st.markdown("</div>", unsafe_allow_html=True)

    with res_col2:
        bg_color = {"Low": "#d4edda", "Medium": "#fff3cd", "High": "#f8d7da"}
        st.markdown(
            f"<div class='metric-card' style='background: {bg_color.get(risk, '#f8f9fa')}'>",
            unsafe_allow_html=True)
        st.markdown(f"<span class='{risk_class}'>⚠️ Risk Level: {risk}</span>",
                    unsafe_allow_html=True)
        st.markdown(f"*{result.get('risk_description', '')}*")
        st.markdown("</div>", unsafe_allow_html=True)

    with res_col3:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        st.markdown("**🧪 Recommended Lab Tests**")
        for test in result.get("lab_tests", []):
            st.markdown(f"- ✅ {test}")
        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("🔬 Detailed Model Predictions", expanded=True):
        det_col1, det_col2 = st.columns(2)
        with det_col1:
            st.markdown("**🌲 Random Forest (Primary)**")
            st.markdown(f"- Disease: {result['disease']} ({result['disease_confidence']}%)")
            st.markdown(f"- Risk: {result.get('risk_level', 'N/A')}")
            if "dt_disease" in result:
                st.markdown("**🌳 Decision Tree**")
                st.markdown(f"- Disease: {result['dt_disease']}")
            if "multi_disease" in result:
                st.markdown("**🎯 MultiOutput**")
                st.markdown(f"- Disease: {result['multi_disease']}")
        with det_col2:
            if "lr_disease" in result:
                st.markdown("**📈 Logistic Regression**")
                st.markdown(f"- Disease: {result['lr_disease']} ({result.get('lr_confidence', 'N/A')}%)")
            if "knn_disease" in result:
                st.markdown("**👥 K-Nearest Neighbors**")
                st.markdown(f"- Disease: {result['knn_disease']}")

    with st.expander("📋 Patient Vitals Summary"):
        cols = st.columns(4)
        metrics = [
            ("Age", f"{patient_data.get('age', '-')}", "years"),
            ("BMI", f"{patient_data.get('bmi', '-')}", "kg/m²"),
            ("BP", f"{patient_data.get('systolic_bp', '-')}/{patient_data.get('diastolic_bp', '-')}", "mmHg"),
            ("Blood Sugar", f"{patient_data.get('blood_sugar', '-')}", "mg/dL"),
            ("Hemoglobin", f"{patient_data.get('hemoglobin', '-')}", "g/dL"),
            ("Symptom Count",
             f"{sum(1 for k in ALL_SYMPTOMS if patient_data.get(k, 0))}", ""),
        ]
        for i, (label, value, unit) in enumerate(metrics):
            cols[i % 4].metric(label, value, unit)


def show_about():
    st.header("ℹ️ About EthioHealth-AI")
    st.markdown("""
    ### 🏥 Clinical Decision Support System

    **EthioHealth-AI** is a machine learning–based clinical decision support system
    for resource-limited healthcare settings like Ethiopia.

    #### 📊 Two Training Datasets

    | Dataset | Source | Records | Features | Targets |
    |---------|--------|---------|----------|---------|
    | **Nubira Hospital** | Real Ethiopian hospital data | ~65K | Vitals + chief complaint | ~60 diagnosis classes |
    | **Symptom-Disease** | Kaggle / GitHub | ~4,920 | 131 binary symptoms | 41 diseases |

    #### 👥 Target Users
    - Doctors / Clinicians, Nurses, Laboratory Technicians, Health Data Analysts

    #### ⚙️ Core Features
    - **Disease Prediction** from symptoms or vitals
    - **Risk Assessment** — Low / Medium / High classification
    - **Lab Test Recommendations** — Disease-specific suggestions
    """)

if __name__ == "__main__":
    main()
