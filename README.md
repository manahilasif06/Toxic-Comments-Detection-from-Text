# Toxic Comments Detection (AIC354 Assignment 4)

End-to-end ML system: TF-IDF + 6 algorithms, evaluated with 10-fold stratified CV on the full 30,000-row dataset and with a stricter leave-one-sentence-out protocol. Binary target: TOXIC vs CLEAN. Best model (Decision Tree) deployed as a Streamlit app.

**Data note:** the dataset has only 17 distinct comment sentences, so random-split scores are ~100% by memorisation. The notebook and app say so explicitly.

- `Toxic_Comments_Detection.ipynb`: full pipeline
- `app.py`: Streamlit web app
- `model/`: trained pipeline and comparison table
- `data/toxic_comments_dataset.csv`: dataset

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`

Live app: https://toxic-comments-detection-from-text-manahilasif06.streamlit.app/
