# Customer churn predictor

Predicts whether a telecom customer is likely to leave (IBM Telco sample dataset).

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Deploy (Streamlit Community Cloud)
1. Push this folder to GitHub, including `churn_model.joblib`.
2. On share.streamlit.io, create an app from the repo with `app.py` as the main file.
3. If loading the model fails, pin the library versions in `requirements.txt`
   to the ones on your computer (`pip freeze`).
