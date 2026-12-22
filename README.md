# Recommendation Systems Portfolio

Three recommendation system projects unified under a single Streamlit app:

1. Music Recommendation System (Spotify API features)
2. Fashion Recommendation System (Image embeddings)
3. Hybrid Recommendation System (TF-IDF content similarity + SVD collaborative filtering + popularity baseline)

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
> **Note:** `women fashion/` images are omitted from the repository to keep browser uploads fast; Fashion similarity scores still run via `embeddings.npy` and `image_paths.npy`.
