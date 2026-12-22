from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Recommendation Systems", layout="wide")
st.title("Recommendation Systems Portfolio")

project = st.sidebar.selectbox(
    "Select Project",
    [
        "1 - Music (Spotify)",
        "2 - Fashion (Image Features)",
        "3 - Hybrid (Fashion + SVD)",
    ],
)


@st.cache_data
def load_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def load_joblib(path: Path):
    return joblib.load(path)


@st.cache_data
def load_npy(path: Path, allow_pickle: bool = False) -> np.ndarray:
    return np.load(path, allow_pickle=allow_pickle)


def resolve_fashion_image(img_root: Path, raw_path: str) -> Path | None:
    cleaned = str(raw_path).replace("\\", "/")
    fname = Path(cleaned).name
    direct = img_root / fname
    if direct.exists():
        return direct
    matches = list(img_root.rglob(fname))
    return matches[0] if matches else None


if project == "1 - Music (Spotify)":
    p_dir = BASE_DIR / "Recommendation Systems1-Music Recommendation System using Spotify"
    df = load_parquet(p_dir / "spotify_clean.parquet")
    scaler = load_joblib(p_dir / "minmax_scaler.joblib")

    num_cols = [c for c in getattr(scaler, "feature_names_in_", []) if c in df.columns]
    if not num_cols:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    label_col = next(
        (c for c in ["track_name", "name", "title"] if c in df.columns),
        df.columns[0],
    )
    track_options = df[label_col].dropna().unique()[:500]
    choice = st.selectbox("Select a track", track_options)
    idx = int(df.index[df[label_col] == choice][0])

    features = df[num_cols].fillna(0)
    X = (
        scaler.transform(features)
        if getattr(scaler, "feature_names_in_", None) is not None
        else features.to_numpy()
    )

    sims = cosine_similarity(X[idx : idx + 1], X).ravel()
    sims[idx] = -1.0
    top_idx = np.argsort(sims)[::-1][:5]

    out = df.iloc[top_idx].copy()
    out["similarity"] = sims[top_idx].round(3)
    st.dataframe(out, width="stretch")

elif project == "2 - Fashion (Image Features)":
    p_dir = BASE_DIR / "Recommendation Systems2-Fashion Recommendation System"
    img_root = p_dir / "women fashion"
    emb = load_npy(p_dir / "embeddings.npy")
    paths = load_npy(p_dir / "image_paths.npy", allow_pickle=True)

    sel_idx = st.selectbox("Select item index", range(len(paths)))

    query_img = resolve_fashion_image(img_root, str(paths[sel_idx]))
    if query_img is not None:
        st.image(str(query_img), caption=f"Selected #{sel_idx}", width=220)

    sims = cosine_similarity(emb[sel_idx : sel_idx + 1], emb).ravel()
    sims[sel_idx] = -1.0
    top_idx = np.argsort(sims)[::-1][:5]

    st.subheader("Top 5 Similar Items")
    cols = st.columns(5)
    for col, i in zip(cols, top_idx):
        img_path = resolve_fashion_image(img_root, str(paths[i]))
        with col:
            if img_path is not None:
                st.image(str(img_path), caption=f"#{i} ({sims[i]:.3f})", width="stretch")
            else:
                st.warning(f"#{i} ({sims[i]:.3f}) - görsel bulunamadı")

else:
    p_dir = BASE_DIR / "Recommendation Systems3-Hybrid Recommendation System"
    df = load_csv(p_dir / "fashion_products_clean.csv").reset_index(drop=True)
    bundle = load_joblib(p_dir / "hybrid_recommender.joblib")

    content_sim = linear_kernel(bundle["tfidf_matrix"], bundle["tfidf_matrix"])
    svd_model = bundle["svd_model"]
    r_min = float(bundle["rating_min"])
    r_max = float(bundle["rating_max"])

    tab1, tab2 = st.tabs(["Hybrid Recommendations", "Popularity Baseline"])

    with tab1:
        if "User ID" in df.columns:
            user_id = st.selectbox("User ID", sorted(df["User ID"].unique()))
        else:
            user_id = 1
            st.caption("Note: User ID column not present in CSV; defaulting to user_id=1 for SVD.")

        product_id = st.selectbox("Product ID", df["Product ID"].tolist())
        alpha = st.slider("Content vs CF weight (alpha)", 0.0, 1.0, 0.5, 0.1)

        idx = int(df.index[df["Product ID"] == product_id][0])
        preds = np.array([svd_model.predict(user_id, pid).est for pid in df["Product ID"]])
        cf_scores = (
            (preds - r_min) / (r_max - r_min)
            if r_max != r_min
            else np.zeros_like(preds)
        )

        scores = alpha * content_sim[idx] + (1.0 - alpha) * cf_scores
        scores[idx] = -1.0
        top_idx = np.argsort(scores)[::-1][:5]

        show_cols = [
            c
            for c in ["Product ID", "Product Name", "Brand", "Category", "Color", "Size", "Rating"]
            if c in df.columns
        ]
        out = df.iloc[top_idx][show_cols].copy()
        out["Hybrid Score"] = scores[top_idx].round(3)
        st.dataframe(out, width="stretch")

    with tab2:
        pop = (
            df.groupby("Product Name")["Rating"]
            .agg(count="size", total="sum", mean="mean")
            .sort_values("total", ascending=False)
        )
        pop["share_pct"] = (pop["total"] / pop["total"].sum() * 100).round(2)
        pop["rank"] = pop["share_pct"].rank(ascending=False)
        st.dataframe(pop.head(10), width="stretch")