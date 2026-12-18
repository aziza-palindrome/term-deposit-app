import joblib
import pandas as pd
import streamlit as st

# loading the saved model
saved = joblib.load('model.joblib')
model = saved['model']
scaler = saved['scaler']
columns = saved['columns']
num_cols = saved['num_cols']

st.title('Term Deposit Predictor')
st.write('This app predicts whether a bank client will open a term deposit '
         'before the bank calls them. The model is KNN (k = 5), trained on the '
         'UCI Bank Marketing dataset (45,211 clients).')

st.header('Client details')
col1, col2 = st.columns(2)

with col1:
    age = st.number_input('Age', min_value=18, max_value=95, value=40)
    job = st.selectbox('Job', ['admin.', 'blue-collar', 'entrepreneur', 'housemaid',
                               'management', 'retired', 'self-employed', 'services',
                               'student', 'technician', 'unemployed', 'unknown'])
    marital = st.selectbox('Marital status', ['married', 'single', 'divorced'])
    education = st.selectbox('Education', ['primary', 'secondary', 'tertiary', 'unknown'])
    balance = st.number_input('Account balance (euros)', min_value=-10000,
                              max_value=110000, value=1000)
    default = st.selectbox('Has credit in default?', ['no', 'yes'])
    housing = st.selectbox('Has a housing loan?', ['no', 'yes'])
    loan = st.selectbox('Has a personal loan?', ['no', 'yes'])

with col2:
    contact = st.selectbox('Contact type', ['cellular', 'telephone', 'unknown'])
    month = st.selectbox('Month of last contact', ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
                                                   'jul', 'aug', 'sep', 'oct', 'nov', 'dec'])
    day = st.slider('Day of the month of last contact', 1, 31, 15)
    campaign = st.slider('Number of calls in this campaign', 1, 50, 1)
    contacted_before = st.selectbox('Was the client contacted in a previous campaign?', ['no', 'yes'])
    if contacted_before == 'yes':
        days_since = st.number_input('Days since the previous contact', min_value=1,
                                     max_value=900, value=100)
        previous = st.number_input('Number of calls before this campaign', min_value=1,
                                   max_value=300, value=1)
        poutcome = st.selectbox('Outcome of the previous campaign',
                                ['success', 'failure', 'other', 'unknown'])
    else:
        days_since = 0
        previous = 0
        poutcome = 'unknown'

if st.button('Predict'):
    # Build one row with the same columns as the original data
    client = pd.DataFrame([{
        'age': age, 'job': job, 'marital': marital, 'education': education,
        'default': 1 if default == 'yes' else 0, 'balance': balance,
        'housing': 1 if housing == 'yes' else 0, 'loan': 1 if loan == 'yes' else 0,
        'contact': contact, 'day': day, 'month': month, 'campaign': campaign,
        'previous': previous, 'poutcome': poutcome,
        'prior_contact': 1 if contacted_before == 'yes' else 0,
        'days_since_prior_contact': days_since}])

    # same preprocessing as in the notebook: one-hot encoding, then scaling
    client = pd.get_dummies(client, dtype=int)
    client = client.reindex(columns=columns, fill_value=0)
    client[num_cols] = scaler.transform(client[num_cols])

    prediction = model.predict(client)[0]
    yes_neighbours = int(round(model.predict_proba(client)[0][1] * 5))

    if prediction == 1:
        st.success('Prediction: YES, the client is likely to open a term deposit. Call this client.')
    else:
        st.error('Prediction: NO, the client is unlikely to open a term deposit.')
    st.write(f'{yes_neighbours} of the 5 most similar clients opened a deposit.')

st.caption('Model results on the test set: F1 = 0.290, recall = 0.197, precision = 0.553. '
           'Call duration is not used, because it is only known after the call.')
