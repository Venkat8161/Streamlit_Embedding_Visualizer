# Embedding Visualizer with FAISS and 3D Plot

This is an interactive **Streamlit** app that lets you generate **text embeddings**, store them in a **FAISS vector database**, visualize them in **3D**, and perform **semantic Top-K retrieval**.

> Ideal for AI beginners, educators, and developers who want to explore how vector similarity works using real sentences.

---

## Features

- Generate sentence embeddings using `all-MiniLM-L6-v2` model from `sentence-transformers`
- Store high-dimensional vectors in **FAISS** for fast similarity search
- Visualize embeddings in **3D space** using **PCA** and **Plotly**
- Add a custom query and visualize its relative position in the embedding space
- Perform **Top-K semantic search** and display most similar sentences
- Easy **reset** to start over without reloading the app

---

## Screenshots

### 1. Welcome/About Section

![Main Interface](screenshots/1-about.png)

### 2. Input and Embed Generation

![Embedding Generation](screenshots/2-generate-embeddings.png)

### 3. Store Embeddings
View your sentence embeddings in 3D space using PCA reduction:
![3D Plot](screenshots/3-store-faiss.png)

### 4. Visuality
View your sentence embeddings in 3D space using PCA reduction:
![3D Visualitzation](screenshots/4-plot.png)

### 5. Query Plot 
Add a new query and see where it lands in relation to other sentences:
Find the most similar sentences to your query:
![Query Plot](screenshots/5-query-plot.png)

### 5. Top-K  
Add a new query and see where it lands in relation to other sentences:
Find the most similar sentences to your query:
![Top-K Results](screenshots/6-top-k.png)

---

## Tech Stack

| Layer         | Tool                         |
|---------------|------------------------------|
| App Framework | [Streamlit](https://streamlit.io) |
| Embedding     | `sentence-transformers`       |
| Vector DB     | [FAISS (Facebook AI)](https://github.com/facebookresearch/faiss) |
| Visualization | `plotly`, `PCA` (from `scikit-learn`) |
| Data Handling | `numpy`, `pandas`            |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/embedding-visualizer.git
cd embedding-visualizer
```

### 2. Create a virtual environment (optional but recommended)

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the App

```bash
streamlit run app.py
```

Open your browser at [http://localhost:8501](http://localhost:8501)

---

## How It Works

### 1. Enter Sentences
Input one sentence per line. Default examples are provided.

### 2. Generate Embeddings
Click the **"Generate Embeddings"** button to compute sentence vectors.

### 3. Store in FAISS
Click **"Store in FAISS Index"** to add those vectors into FAISS (for search).

### 4. Visualize in 3D
Click **"Show 3D Plot"** to see a PCA projection of sentence embeddings.

### 5. Add a Query
Enter a new sentence and click **"Plot Query in 3D"** to compare it visually.

### 6. Find Top-K
Enter another query and use the **"Find Top-K Matches"** feature to discover most similar sentences.

---

## Project Structure

```
embedding-visualizer/
│
├── app.py                # Streamlit application
├── requirements.txt      # Python dependencies
├── screenshots/          # Optional: demo images
└── README.md             # You are here
```

---

## Future Ideas

- Highlight Top-K results in the 3D plot  
- Option to select different transformer models  
- Save and reload stored FAISS indices

---

## License

This project is licensed under the MIT License.

---

> Star the repo ⭐ if you find this useful. Happy embedding!