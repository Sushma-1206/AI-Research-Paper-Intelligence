# AI Research Paper Intelligence System

An NLP-powered semantic search and document intelligence system built for searching, summarizing, and extracting key phrases from a corpus of over 117,000+ Hugging Face Machine Learning research papers.

---

## 👤 Project & Author Metadata
* **Author:** Sushma Kumari
* **Education:** B.Tech CSE (AI & ML), KG Reddy College of Engineering & Technology
* **Internship Program:** Coding Blocks School of Technology (CBSOT) – Summer 2026
* **Dataset:** Hugging Face `CShorten/ML-ArXiv-Papers`

---

## 🚀 Key Features

* **Semantic Search (FAISS & Sentence Transformers)**: Performs contextual searching on papers using Sentence Embeddings (`all-MiniLM-L6-v2`) and Facebook AI Similarity Search (FAISS). Unlike simple keyword search, it understands the underlying concepts (e.g., matching "neural net" when searching for "deep learning").
* **AI-Powered Summarization (DistilBART)**: Uses a state-of-the-art Sequence-to-Sequence transformer model (`sshleifer/distilbart-cnn-12-6`) to generate concise, highly readable summaries of research paper abstracts.
* **Keyphrase Extraction (KeyBERT)**: Implements phrase-level n-gram keyword extraction using KeyBERT, allowing researchers to quickly grasp the core concepts of the papers.

---

## 🛠️ Tech Stack & Libraries

| Component | Technology / Library |
|---|---|
| **Embedding Generation** | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| **Vector Database / Indexing** | `faiss-cpu` (Facebook AI Similarity Search) |
| **AI Summarization** | `transformers` (`distilbart-cnn-12-6`) |
| **Keyphrase Extraction** | `keybert` |
| **Dataset Host** | Hugging Face Dataset Hub (`CShorten/ML-ArXiv-Papers`) |
| **Data Manipulation** | `pandas`, `numpy`, `datasets` |

---

## 📈 System Workflow

```mermaid
graph TD
    A[Hugging Face Dataset] -->|Load train split| B(Pandas DataFrame)
    B -->|Preprocessing: Merge Title & Abstract| C(Paper Text Column)
    C -->|SentenceTransformer| D(384-Dim Vectors)
    D -->|L2 Normalization| E(Normalized Embeddings)
    E -->|Add to index| F[FAISS IndexFlatIP]
    
    Query[User Search Query] -->|SentenceTransformer| G(Query Vector)
    G -->|L2 Normalization| H(Normalized Query Vector)
    H -->|Similarity Search| F
    
    F -->|Return Top K Matches| I[Most Relevant Papers]
    I -->|DistilBART Pipeline| J[AI Generated Summaries]
    I -->|KeyBERT Pipeline| K[Extracted Keyphrases]
```

---

## 📂 Project Structure

```text
├── AI_Research_Paper_Intelligence.ipynb   # Main Jupyter notebook containing implementation
├── requirements.txt                        # Dependency file for easy replication
└── README.md                               # Project documentation
```

---

## 💻 Installation & Setup

### 1. Prerequisites
Ensure you have Python 3.10+ installed.

### 2. Install Dependencies
Clone the repository and install the required Python libraries using the command:
```bash
pip install -r requirements.txt
```

### 3. Run the Project
Open the Jupyter Notebook and execute all cells:
```bash
jupyter notebook AI_Research_Paper_Intelligence.ipynb
```

---

## 📝 Performance & Optimization Notes
* The model loads and processes a subset of the dataset for demonstration purposes. To run it at full scale (50,000 papers), modify the dataset slice in Step 3 (`df.head(50000)`).
* Embedding generation for 50,000 papers takes approximately 10–20 minutes on standard CPU threads, but runs instantly once the `.npy` index file is saved locally to the `data/` directory.
