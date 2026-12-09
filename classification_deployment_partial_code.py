# The 5-Week Machine Learning Engineer Challenge - Week 5 - Classification Deployment

# Importing the libraries
import joblib
import streamlit as st

# Loading the trained model
model = joblib.load("ensemble_classifier.joblib")

# Creating the Streamlit app title
st.title("🧠 Alzheimer's Disease Prediction")

# Adding a short description of the app
st.write("Enter the patient's medical information below to predict whether the patient is likely to have Alzheimer's disease.")

# Gathering the user inputs (the features)
patient_id = st.number_input(
    "Patient ID",
    min_value=6900,
    max_value=7000,
    value=6900,
    step=1
)
age = st.slider(
    "Age",
    min_value=60,
    max_value=90,
    value=75,
    step=1
)
gender_label = st.selectbox(
    "Gender",
    ["Male", "Female"],
    index=0
)
gender = 0 if gender_label == "Male" else 1
ethnicity_label = st.selectbox(
    "Ethnicity",
    ["Caucasian", "African American", "Asian", "Other"],
    index=0
)
ethnicity_mapping = {
    "Caucasian": 0,
    "African American": 1,
    "Asian": 2,
    "Other": 3
}
ethnicity = ethnicity_mapping[ethnicity_label]
education_label = st.selectbox(
    "Education Level",
    ["None", "High School", "Bachelor's", "Higher"],
    index=2
)
education_mapping = {
    "None": 0,
    "High School": 1,
    "Bachelor's": 2,
    "Higher": 3
}
education_level = education_mapping[education_label]
bmi = st.slider(
    "BMI",
    min_value=15.0,
    max_value=40.0,
    value=33.0,
    step=0.1
)
smoking = st.selectbox(
    "Smoking",
    [0, 1],
    index=0,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
alcohol_consumption = st.slider(
    "Weekly Alcohol Consumption",
    min_value=0.0,
    max_value=20.0,
    value=8.0,
    step=0.1
)
physical_activity = st.slider(
    "Weekly Physical Activity (hours)",
    min_value=0.0,
    max_value=10.0,
    value=7.0,
    step=0.1
)
diet_quality = st.slider(
    "Diet Quality Score",
    min_value=0.0,
    max_value=10.0,
    value=8.0,
    step=0.1
)
sleep_quality = st.slider(
    "Sleep Quality Score",
    min_value=4.0,
    max_value=10.0,
    value=10.0,
    step=0.1
)
family_history_alzheimers = st.selectbox(
    "Family History of Alzheimer's",
    [0, 1],
    index=0,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
cardiovascular_disease = st.selectbox(
    "Cardiovascular Disease",
    [0, 1],
    index=0,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
diabetes = st.selectbox(
    "Diabetes",
    [0, 1],
    index=0,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
depression = st.selectbox(
    "Depression",
    [0, 1],
    index=0,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
head_injury = st.selectbox(
    "History of Head Injury",
    [0, 1],
    index=0,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
hypertension = st.selectbox(
    "Hypertension",
    [0, 1],
    index=0,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
systolic_bp = st.slider(
    "Systolic Blood Pressure (mmHg)",
    min_value=90,
    max_value=180,
    value=166,
    step=1
)
diastolic_bp = st.slider(
    "Diastolic Blood Pressure (mmHg)",
    min_value=60,
    max_value=120,
    value=78,
    step=1
)
cholesterol_total = st.slider(
    "Total Cholesterol (mg/dL)",
    min_value=150.0,
    max_value=300.0,
    value=283.0,
    step=0.1
)
cholesterol_ldl = st.slider(
    "LDL Cholesterol (mg/dL)",
    min_value=50.0,
    max_value=200.0,
    value=92.0,
    step=0.1
)
cholesterol_hdl = st.slider(
    "HDL Cholesterol (mg/dL)",
    min_value=20.0,
    max_value=100.0,
    value=82.0,
    step=0.1
)
cholesterol_triglycerides = st.slider(
    "Triglycerides (mg/dL)",
    min_value=50.0,
    max_value=400.0,
    value=217.0,
    step=0.1
)
mmse = st.slider(
    "MMSE Score",
    min_value=0.0,
    max_value=30.0,
    value=11.0,
    step=0.1
)
functional_assessment = st.slider(
    "Functional Assessment Score",
    min_value=0.0,
    max_value=10.0,
    value=6.0,
    step=0.1
)
memory_complaints = st.selectbox(
    "Memory Complaints",
    [0, 1],
    index=0,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
behavioral_problems = st.selectbox(
    "Behavioral Problems",
    [0, 1],
    index=1,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
adl = st.slider(
    "Activities of Daily Living (ADL) Score",
    min_value=0.0,
    max_value=10.0,
    value=8.0,
    step=0.1
)
confusion = st.selectbox(
    "Confusion",
    [0, 1],
    index=0,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
disorientation = st.selectbox(
    "Disorientation",
    [0, 1],
    index=1,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
personality_changes = st.selectbox(
    "Personality Changes",
    [0, 1],
    index=0,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
difficulty_completing_tasks = st.selectbox(
    "Difficulty Completing Tasks",
    [0, 1],
    index=0,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
forgetfulness = st.selectbox(
    "Forgetfulness",
    [0, 1],
    index=1,
    format_func=lambda x: "Yes" if x == 1 else "No"
)
input_data = [[
    patient_id,
    age,
    gender,
    ethnicity,
    education_level,
    bmi,
    smoking,
    alcohol_consumption,
    physical_activity,
    diet_quality,
    sleep_quality,
    family_history_alzheimers,
    cardiovascular_disease,
    diabetes,
    depression,
    head_injury,
    hypertension,
    systolic_bp,
    diastolic_bp,
    cholesterol_total,
    cholesterol_ldl,
    cholesterol_hdl,
    cholesterol_triglycerides,
    mmse,
    functional_assessment,
    memory_complaints,
    behavioral_problems,
    adl,
    confusion,
    disorientation,
    personality_changes,
    difficulty_completing_tasks,
    forgetfulness
]]

# Creating the prediction button in the app
predict_button = st.button("Predict")

# Making and displaying the prediction in the app
if predict_button:
    prediction = model.predict(input_data)[0]
    prediction_probability = model.predict_proba(input_data)[0]
    if prediction == 1:
        st.error("Prediction: Alzheimer's Disease")
    else:
        st.success("Prediction: No Alzheimer's Disease")
    st.write(
        "Probability of Alzheimer's Disease: "
        f"{prediction_probability[1] * 100:.2f}%"
    )

# Finally, open a new Terminal, go into the folder that contains the classification_deployment_complete_code.py file, and enter the Bash command: python -m streamlit run classification_deployment_complete_code.py