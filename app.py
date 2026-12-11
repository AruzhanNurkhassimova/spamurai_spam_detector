import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------- 1. Load the saved model (no retraining) ----------
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

model = load_model()
FEATURES = list(model.feature_names_in_)   # the 57 column names, in the training order


# ---------- 2. Turn e-mail text into the 57 Spambase features ----------
def text_to_features(text):
    words = re.findall(r"[A-Za-z0-9]+", text)          # a "word" = letters/digits only
    words_lower = [w.lower() for w in words]
    n_words = max(len(words), 1)
    n_chars = max(len(text), 1)

    caps_runs = [len(r) for r in re.findall(r"[A-Z]+", text)]  # runs of CAPITAL letters
    if not caps_runs:
        caps_runs = [1]

    row = {}
    for name in FEATURES:
        if name.startswith("word_freq_"):
            w = name[len("word_freq_"):]
            row[name] = 100 * words_lower.count(w) / n_words
        elif name.startswith("char_freq_"):
            c = name[len("char_freq_"):]
            row[name] = 100 * text.count(c) / n_chars
        elif name == "capital_run_length_average":
            row[name] = float(np.mean(caps_runs))
        elif name == "capital_run_length_longest":
            row[name] = max(caps_runs)
        elif name == "capital_run_length_total":
            row[name] = sum(caps_runs)
    return pd.DataFrame([row], columns=FEATURES)


# ---------- 3. Example e-mails for the demo ----------
SPAM_EXAMPLE = (
    "CONGRATULATIONS!!! You have been selected to receive FREE MONEY! "
    "Order now and get $1000 credit for your business. "
    "Click here! 100% FREE, act NOW!!! $$$"
)
NORMAL_EXAMPLE = (
    "Hi, the project meeting is moved to 3 pm tomorrow. "
    "Please bring the lab report and the data from the conference. "
    "I will send the original table to your edu address. Thanks."
)

def put_example(text):
    st.session_state["email"] = text


# ---------- 4. The page ----------
st.title("📧 Spam E-mail Detector")
st.write(
    "Paste the text of an e-mail and the app predicts whether it is **spam** or **not spam**. "
    "It uses a Logistic Regression model trained on the Spambase dataset "
    "(4,210 e-mails, 57 features, test accuracy 0.938)."
)

c1, c2 = st.columns(2)
c1.button("Example: spam", on_click=put_example, args=(SPAM_EXAMPLE,))
c2.button("Example: normal e-mail", on_click=put_example, args=(NORMAL_EXAMPLE,))

text = st.text_area("E-mail text", key="email", height=200,
                    placeholder="Paste an e-mail here...")

if st.button("Predict", type="primary"):
    if not text.strip():
        st.warning("Please enter some e-mail text first.")
    else:
        X = text_to_features(text)
        pred = model.predict(X)[0]
        prob_spam = model.predict_proba(X)[0][1]

        if pred == 1:
            st.error(f"Prediction: SPAM  (probability of spam: {prob_spam:.0%})")
        else:
            st.success(f"Prediction: NOT SPAM  (probability of spam: {prob_spam:.0%})")

        with st.expander("What the model saw (features that are not zero)"):
            nonzero = X.T[X.T[0] > 0].round(2)
            nonzero.columns = ["value"]
            st.dataframe(nonzero)
