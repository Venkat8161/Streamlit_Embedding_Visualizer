# app.py

import streamlit as st
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import io

from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")
model.save('./local_model')

# --- Page config ---
st.set_page_config(page_title="Embedding Visualizer", layout="wide")

# --- Title & Description ---
st.title("🔍 Embedding Visualizer with FAISS and 3D Plot")
st.markdown("""
Welcome to the **Embedding Visualizer** app!  
This interactive tool demonstrates how text embeddings are generated, stored in a vector database (FAISS), and visualized in 3D space.

**Steps covered:**
1. Input sample sentences  
2. Generate embeddings  
3. Store them in FAISS  
4. Visualize in 3D  
5. Search with a new query and see where it lands
""")

# --- Load Embedding Model ---
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

st.subheader("Step 1: Input Sample Sentences")
# --- Input Text Area ---
default_sentences = [
    "The sky is blue.",
    "I love machine learning.",
    "Pizza is delicious.",
    "Streamlit is great for building apps.",
    "Dogs are loyal companions."
]
sentences = st.text_area("Enter one sentence per line:", "\n".join(default_sentences), height=150)
sentence_list = [s.strip() for s in sentences.split("\n") if s.strip()]


st.subheader("Step 2: Generate Embeddings")
# --- Generate Embeddings ---
if st.button("Generate Embeddings"):
    with st.spinner("Generating embeddings..."):
        embeddings = model.encode(sentence_list, show_progress_bar=False)
        st.session_state.embeddings = embeddings
        st.session_state.sentence_list = sentence_list
        st.session_state.show_embeddings = True
        st.session_state.show_plot = False
        st.session_state.show_query_plot = False
        st.success("Embeddings generated!")

if st.session_state.get("show_embeddings", False):
    st.write("Shape of embedding matrix:", st.session_state.embeddings.shape)
    st.dataframe(st.session_state.embeddings[:5], height=200)

st.subheader("Step 3: Store in FAISS Index")
# --- Create FAISS Index ---
def create_faiss_index(vectors: np.ndarray):
    dim = vectors.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vectors.astype(np.float32))
    return index

# --- Store in FAISS Index ---
if st.button("Store in FAISS Index"):
    if 'embeddings' in st.session_state:
        faiss_index = create_faiss_index(st.session_state.embeddings)
        st.session_state.index = faiss_index
        st.success(f"Stored {st.session_state.embeddings.shape[0]} vectors in FAISS index.")
    else:
        st.warning("Please generate embeddings first.")

# --- 3D Visualization ---
st.subheader("Step 4: Visualize Embeddings in 3D")

if st.button("Show 3D Plot"):
    if 'embeddings' in st.session_state:
        st.session_state.show_plot = True
    else:
        st.warning("Generate and store embeddings first.")

if st.session_state.get("show_plot", False):
    embeddings_3d = PCA(n_components=3).fit_transform(st.session_state.embeddings)

    df = pd.DataFrame(embeddings_3d, columns=["x", "y", "z"])
    df["text"] = st.session_state.sentence_list

    st.markdown("#### 📄 3D Embedding Coordinates")
    st.dataframe(df, use_container_width=True)

    fig = px.scatter_3d(
        df, x="x", y="y", z="z", text="text",
        color="text", width=800, height=600,
        hover_name="text"
    )
    fig.update_traces(marker=dict(size=6))
    fig.update_layout(margin=dict(l=0, r=0, b=0, t=0))

    st.plotly_chart(fig, use_container_width=True)


# --- Query Input and Visualization ---
st.subheader("Step 5: Add a New Query and Visualize")

query = st.text_input("Enter a new sentence to compare:", key="query_input")

if st.button("Plot Query in 3D"):
    if not query.strip():
        st.warning("Please enter a sentence.")
    elif 'embeddings' not in st.session_state:
        st.warning("Generate and store base embeddings first.")
    else:
        st.session_state.query_text = query
        st.session_state.show_query_plot = True

if st.session_state.get("show_query_plot", False):
    query_embedding = model.encode([st.session_state.query_text])
    combined = np.vstack([st.session_state.embeddings, query_embedding])
    reduced = PCA(n_components=3).fit_transform(combined)

    df = pd.DataFrame(reduced, columns=["x", "y", "z"])
    labels = st.session_state.sentence_list + ["[Your Query]"]
    df["text"] = labels
    df["color"] = ["Original"] * (len(labels) - 1) + ["Query"]

    st.markdown("#### 📄 3D Embedding Coordinates with Query")
    st.dataframe(df, use_container_width=True)

    fig = go.Figure()
    for i, row in df.iterrows():
        fig.add_trace(go.Scatter3d(
            x=[row['x']], y=[row['y']], z=[row['z']],
            mode='markers+text',
            text=[row['text']],
            textposition="top center",
            marker=dict(
                size=6,
                color='red' if row['color'] == "Query" else 'blue'
            ),
            name=row['text']
        ))

    fig.update_layout(
        scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z'),
        margin=dict(l=0, r=0, b=0, t=0),
        height=600
    )

    st.plotly_chart(fig, use_container_width=True)



# --- Top-K Retrieval from FAISS Index ---
st.subheader("Step 6: Top-K Retrieval using FAISS")

topk_query = st.text_input("Enter a sentence to retrieve similar items:", "", key="topk_query_input")
top_k = st.slider("Select number of Top-K results", min_value=1, max_value=10, value=3)

if st.button("Find Top-K Matches"):
    if not topk_query.strip():
        st.warning("Please enter a sentence.")
    elif 'index' not in st.session_state:
        st.warning("FAISS index not found. Please store embeddings first.")
    else:
        # Normalize query embedding for cosine similarity via L2 distance
        query_vec = model.encode([topk_query])
        query_vec = query_vec / np.linalg.norm(query_vec, axis=1, keepdims=True)

        # FAISS Search
        distances, indices = st.session_state.index.search(query_vec.astype(np.float32), top_k)

        results = []
        for idx, dist in zip(indices[0], distances[0]):
            if 0 <= idx < len(st.session_state.sentence_list):
                results.append({
                    "Matched Sentence": st.session_state.sentence_list[idx],
                    "L2 Distance": round(float(dist), 4)
                })

        st.markdown("#### 🔍 Top-K Most Similar Sentences")
        st.dataframe(pd.DataFrame(results), use_container_width=True)

st.markdown("---")

# --- Reset Button ---
if st.button("🔄 Reset App"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state.query_input = "" # Reset query input
    st.session_state.topk_query_input = "" # Reset top-k query input
    st.rerun()

