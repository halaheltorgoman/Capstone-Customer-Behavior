# save as app.py
import streamlit as st
import joblib
clf = joblib.load('notebooks/cluster_classifier.joblib')
reg = joblib.load('notebooks/spend_regressor.joblib')

st.title("Customer Behavior Intelligence Demo")
f0 = st.number_input('feature_0', value=0.0)
f1 = st.number_input('feature_1', value=0.0)
f2 = st.number_input('feature_2', value=0.0)
f3 = st.number_input('feature_3', value=0.0)
f4 = st.number_input('feature_4', value=0.0)

if st.button('Predict'):
    cluster = clf.predict([[f0,f1,f2,f3,f4]])[0]
    st.write('Predicted cluster:', cluster)
  
    spending = reg.predict([[f0,f1,f2,f3,f4]])[0]
    st.write('Predicted spending:', round(float(spending),2))
