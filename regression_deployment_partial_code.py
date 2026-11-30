# The 5-Week Machine Learning Engineer Challenge - Week 5 - Regression Deployment

# Importing the libraries
import joblib
import streamlit as st

# Loading the trained model
model = joblib.load("ensemble_regressor.joblib")

# Creating the Streamlit app title
st.title("⚡ Power Plant Energy Prediction")

# Adding a short description of the app
st.write(
    "Enter the power plant's operating conditions below to predict its net hourly electrical energy output."
)

# Gathering the user inputs (the features)
ambient_temperature = st.slider(
    "Ambient Temperature (°C)",
    min_value=1.81,
    max_value=37.11,
    value=22.00,
    step=0.01
)
exhaust_vacuum = st.slider(
    "Exhaust Vacuum (cm Hg)",
    min_value=25.36,
    max_value=81.56,
    value=63.00,
    step=0.01
)
ambient_pressure = st.slider(
    "Ambient Pressure (millibar)",
    min_value=992.89,
    max_value=1033.30,
    value=1017.00,
    step=0.01
)
relative_humidity = st.slider(
    "Relative Humidity (%)",
    min_value=25.56,
    max_value=100.16,
    value=68.00,
    step=0.01
)
input_data = [[
    ambient_temperature,
    exhaust_vacuum,
    ambient_pressure,
    relative_humidity
]]

# Creating the prediction button in the app
predict_button = st.button("Predict")

# Making and displaying the prediction in the app
if predict_button:
    prediction = model.predict(input_data)[0]
    st.success(
        "Predicted Net Hourly Electrical Energy Output: "
        f"{prediction:.2f} MW"
    )

# Finally, open a new Terminal, go into the folder that contains the regression_deployment_complete_code.py file, and enter the Bash command: python -m streamlit run regression_deployment_complete_code.py