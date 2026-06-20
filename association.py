import streamlit as st
import pandas as pd

# Load association rules
rules_top10 = pd.read_pickle("rules_top10.pkl")

st.title("Hospital Patient Risk Assessment")

st.write("Select patient's conditions:")

# Input features only
features = [
    'bmi_high',
    'hypertension',
    'diabetes',
    'chronic_Kidney_Disease',
    'resp_infection',
    'icu',
    'dialysis',
    'smoker',
    'low_activity'
]

# User input - FIX: Keep the dictionary key as the raw feature string
patient = {}
for f in features:
    # The key is 'bmi_high', but the user sees 'Bmi High'
    patient[f] = st.checkbox(label=f.replace("_", " ").title(), key=f)


# Risk prediction function
def patient_max_risk(patient, rules_df):
    risk = []

    for _, row in rules_df.iterrows():
        # Note: antecedents and consequents are frozensets
        antecedent = row['antecedents']
        consequent = row['consequents']
        confidence = row['confidence']
        lift = row['lift']

        # Check if patient matches antecedent
        # Because patient keys are now 'bmi_high', this evaluation works flawlessly
        match = all(patient.get(f, False) for f in antecedent)

        if match:
            for disease in consequent:
                risk.append({
                    'Prediction': disease,
                    'Confidence (%)': round(confidence * 100, 2),
                    'Lift': round(lift, 2),
                    'Matched Rule': ", ".join(list(antecedent))
                })

    if risk:
        df = pd.DataFrame(risk)

        # Keep highest confidence prediction
        df = df.groupby(
            'Prediction',
            as_index=False
        ).agg({
            'Confidence (%)': 'max',
            'Lift': 'max',
            'Matched Rule': 'first'
        })

        return df.sort_values(
            by='Confidence (%)',
            ascending=False
        )
    else:
        return pd.DataFrame()


# Button action
if st.button("Calculate Risk"):
    df_risk = patient_max_risk(patient, rules_top10)

    if df_risk.empty:
        st.warning("No matching association rules found for the selected conditions.")
    else:
        st.success("Predicted Patient Risks")
        st.dataframe(df_risk, use_container_width=True)

        st.subheader("JSON Output")
        st.json(df_risk.to_dict(orient='records'))