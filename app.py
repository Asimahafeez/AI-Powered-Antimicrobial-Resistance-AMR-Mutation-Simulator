
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title='AMR Mutation Simulator (Advanced)', layout='centered')
st.title('AMR Mutation Simulator — Advanced Demo')

st.markdown('''
Predict antibiotic resistance probability for bacterial proteins based on mutation features.
**Note:** This is a demo pipeline. Replace synthetic model and data with real datasets (CARD, PDB) for research-grade results.
''')

# Load model
model_data = joblib.load('model.joblib')
model = model_data['model']
features = model_data['features']

st.sidebar.header('Input Protein Features')
protein_length = st.sidebar.number_input('Protein length (aa)', min_value=10, max_value=5000, value=300)
num_mutations = st.sidebar.number_input('Number of mutations', min_value=0, max_value=100, value=3)
hydrophobicity = st.sidebar.slider('Avg hydrophobicity (-1 to 1)', -1.0, 1.0, 0.0)

uploaded_file = st.sidebar.file_uploader("Upload CSV with mutation data (optional)", type="csv")

if uploaded_file:
    df_input = pd.read_csv(uploaded_file)
    predictions = model.predict_proba(df_input[features])[:,1]
    df_input['resistance_prob'] = predictions
    st.subheader("Predictions for uploaded file")
    st.dataframe(df_input)
    st.download_button("Download results as CSV", df_input.to_csv(index=False), file_name="predictions.csv")
else:
    X = [[protein_length, num_mutations, hydrophobicity]]
    prob = model.predict_proba(X)[0][1]
    pred = model.predict(X)[0]
    st.subheader("Prediction Result")
    st.write(f"**Resistance probability:** {prob:.3f}")
    st.write("**Interpretation:**", "Likely resistant" if pred==1 else "Likely susceptible")

st.markdown('---')
st.header('Sample Dataset (Demo)')
sample_df = pd.read_csv('sample_data.csv')
st.dataframe(sample_df.head(10))

st.markdown('''
## How to run
1. `pip install -r requirements.txt`
2. `streamlit run app.py`
3. Enter features or upload CSV.
''')
