"""Toxic Comments Detector: Streamlit web app (AIC354 Assignment 4, Abdul Muqeet).

Loads the TF-IDF pipeline trained in Toxic_Comments_Detection.ipynb. If the saved model cannot be loaded
(e.g. scikit-learn version mismatch) and data/toxic_comments_dataset.csv exists, it retrains a Decision Tree.
"""
import os
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

MODEL_PATH = "model/toxic_model.joblib"
DATA_PATH = "data/toxic_comments_dataset.csv"

st.set_page_config(page_title="Toxic Comments Detector", page_icon="🛡️", layout="centered")


def clean_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"[^a-z\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    try:
        b = joblib.load(MODEL_PATH)
        return b["pipeline"], b
    except Exception:
        if not os.path.exists(DATA_PATH):
            raise
        df = pd.read_csv(DATA_PATH)
        X = df["Comment_Text"].apply(clean_text).tolist()
        y = (df["Toxicity_Label"] != "Clean").astype(int).to_numpy()
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)),
            ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
        ]).fit(X, y)
        return pipe, {"model_name": "Decision Tree (retrained)"}


def toxic_score(pipe, text):
    x = clean_text(text)
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return float(pipe.predict_proba([x])[0][1])
    return float(1 / (1 + np.exp(-2 * pipe.decision_function([x])[0])))


def top_words(pipe, text, k=6):
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "coef_"):
        w = clf.coef_.ravel()
    elif hasattr(clf, "feature_log_prob_"):
        w = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    else:
        return [], []
    tf = pipe.named_steps["tfidf"]
    v = tf.transform([clean_text(text)])
    f = tf.get_feature_names_out()
    c = sorted(((f[i], v[0, i] * w[i]) for i in v.nonzero()[1]), key=lambda kv: kv[1])
    return [t for t, s in c[::-1][:k] if s > 0], [t for t, s in c[:k] if s < 0]


EXAMPLES = {
    "Dataset-style toxic": "This comment is rude and disrespectful.",
    "Dataset-style clean": "Thank you for sharing this perspective with the community.",
    "Real-world insult (see limitations)": "You are a complete idiot and nobody wants you here.",
    "Real-world friendly": "Great article, thanks for sharing your insights.",
}

pipe, info = load_model()

st.title("🛡️ Toxic Comments Detector")
st.caption("Enter an English comment. A TF-IDF + machine learning model predicts TOXIC or CLEAN.")
st.warning(
    "**Educational demo with a known limitation.** The training data has only 17 distinct sentences that *describe* "
    "toxicity (e.g. \"this comment is rude\") rather than real insults, so the model can miss genuine abusive "
    "language. Do not use it for real moderation decisions."
)

choice = st.selectbox("Try an example (optional)", ["(write my own)"] + list(EXAMPLES))
text = st.text_area("Comment", value=EXAMPLES.get(choice, ""), height=120, key=f"c_{choice}")

if st.button("Analyse comment", type="primary"):
    if len(text.split()) < 3:
        st.warning("Please enter a comment with at least 3 words.")
    else:
        p = toxic_score(pipe, text)
        if p >= 0.5:
            st.error(f"Prediction: **TOXIC**  (score {p:.2f})")
        else:
            st.success(f"Prediction: **CLEAN**  (toxic score {p:.2f})")
        st.progress(min(max(p, 0.0), 1.0), text=f"Toxic score: {p:.2f}")
        t_w, c_w = top_words(pipe, text)
        if t_w or c_w:
            c1, c2 = st.columns(2)
            c1.markdown("**Words pushing towards TOXIC**  \n" + (", ".join(t_w) or "-"))
            c2.markdown("**Words pushing towards CLEAN**  \n" + (", ".join(c_w) or "-"))

with st.expander("About this model"):
    n = info
    if "strict_f1" in n:
        st.markdown(
            f"* Model: **{n['model_name']}** on TF-IDF features.\n"
            f"* 10-fold CV on all 30,000 rows: accuracy **{n['cv10_accuracy']:.1%}** (inflated: the same 17 sentences repeat).\n"
            f"* Strict leave-one-sentence-out: accuracy **{n['strict_accuracy']:.1%}**, F1 **{n['strict_f1']:.1%}**.\n"
            f"* Hand-written comments not in the dataset: accuracy **{n['handwritten_accuracy']:.0%}** (10 comments).\n"
            "* Binary task: Toxic, Severe_Toxic, Threat and Identity_Attack are merged into TOXIC."
        )
    else:
        st.markdown(f"* Model: **{n['model_name']}** (retrained from `data/`).")
