import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title='AMR Mutation Simulator (Advanced)', layout='centered')
st.title('AMR Mutation Simulator — Advanced Demo')

st.markdown('''
Predict antibiotic resistance probability for bacterial proteins based on mutation features.
**Note:** This is a demo pipeline. Replace synthetic model and data with real datasets (CARD, PDB) for research-grade results.
''')

# Deployment-friendly paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'model.joblib')
sample_path = os.path.join(BASE_DIR, 'sample_data.csv')

# Load model
try:
    model_data = joblib.load(model_path)
    model = model_data['model']
    features = model_data['features']
except Exception as e:
    st.error(f"Model file missing or corrupted: {e}")
    st.stop()

st.sidebar.header('Input Protein Features')

# Flexible numerical input
def input_number(label, default, min_val=None, max_val=None, step=None):
    return st.sidebar.number_input(
        label, value=float(default), min_value=min_val, max_value=max_val, step=step, format="%.4f"
    )

protein_length = input_number('Protein length (aa)', 300, 10, 5000)
num_mutations = input_number('Number of mutations', 3, 0, 100)
hydrophobicity = st.sidebar.slider('Avg hydrophobicity (-1 to 1)', -1.0, 1.0, 0.0, 0.01)

uploaded_file = st.sidebar.file_uploader("Upload CSV with mutation data (optional)", type="csv")

if uploaded_file:
    try:
        df_input = pd.read_csv(uploaded_file)
        for feat in features:
            if feat not in df_input.columns:
                st.error(f"Uploaded CSV must contain column: {feat}")
                st.stop()
        predictions = model.predict_proba(df_input[features].astype(float))[:,1]
        df_input['resistance_prob'] = predictions
        st.subheader("Predictions for uploaded file")
        st.dataframe(df_input)
        st.download_button("Download results as CSV", df_input.to_csv(index=False), file_name="predictions.csv")
    except Exception as e:
        st.error(f"Error processing uploaded file: {e}")
else:
    X = np.array([[protein_length, num_mutations, hydrophobicity]], dtype=float)
    prob = model.predict_proba(X)[0][1]
    pred = model.predict(X)[0]
    st.subheader("Prediction Result")
    st.write(f"**Resistance probability:** {prob:.3f}")
    st.write("**Interpretation:**", "Likely resistant" if pred==1 else "Likely susceptible")

st.markdown('---')
st.header('Sample Dataset (Demo)')
try:
    sample_df = pd.read_csv(sample_path)
    st.dataframe(sample_df.head(10))
except Exception as e:
    st.warning(f"Sample data not found: {e}")

st.markdown('''
## How to run
1. `pip install -r requirements.txt`
2. `streamlit run app.py`
3. Enter features or upload CSV.
''')
