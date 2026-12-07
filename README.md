# Azure OpenAI + LlamaIndex + ChromaDB RAG System

A learner-friendly, industry-grade **Retrieval-Augmented Generation (RAG)** hands-on lab built with **LlamaIndex**, **Azure OpenAI (`gpt-4o` + `text-embedding-3-small`)**, and **ChromaDB**.

---

## 📁 Project Structure

```text
azure-LlamaIndex-qna/
├── data/
│   └── qna/
│       ├── Andaman.txt                              # 5N/6D Andaman tour itinerary
│       ├── Europe.txt                               # 9N/10D Multi-country Europe itinerary
│       ├── Paris.txt                                # 4N/5D Dedicated Paris itinerary
│       └── Swiss.txt                                # 6N/7D Switzerland itinerary
├── qna-quickstart-with-gpt-index/
│   ├── Kerala_Package.txt                           # Sample new document used in Upsert/Delete labs
│   ├── qna-quickstart-with-llama-index.ipynb        # Lab 1: Minimal hello-world RAG
│   ├── llama-index-rag.ipynb                        # Lab 2: Basic JSON-backed RAG (SimpleVectorStore)
│   └── llama-index-chromadb-rag.ipynb               # Lab 3: Industry-Grade RAG with ChromaDB ⭐
├── .env                                             # Azure OpenAI credentials (git-ignored)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🎯 Why Upgrade from `llama-index-rag.ipynb` to ChromaDB?

When teaching RAG, students typically start with LlamaIndex's built-in `SimpleVectorStore` (`llama-index-rag.ipynb`), then ask: **"Why isn't this production-ready?"**

| Dimension | Basic Notebook (`llama-index-rag.ipynb`) | Industry-Grade Notebook (`llama-index-chromadb-rag.ipynb`) |
| :--- | :--- | :--- |
| **Vector Storage** | Saves embeddings to flat JSON (`./storage/default__vector_store.json`) and loads everything into RAM. | Uses **ChromaDB (`PersistentClient`)** backed by **SQLite + HNSW** cosine indexing on disk (`./chroma_db`). |
| **Search Speed** | Brute-force linear scan in Python ($O(N)$). | Approximate Nearest Neighbor (**HNSW**) graph search ($O(\log N)$). |
| **Chunk Size** | `1024` tokens — swallows short travel brochures into a single oversized chunk. | `512` tokens (`64` overlap) via `SentenceSplitter` — captures day-by-day itinerary sections cleanly. |
| **Source Transparency** | Prints only raw LLM text (`print(response)`). | Prints **source filenames** and **similarity scores** (`response.source_nodes`). |
| **Metadata Filtering** | None — mixes up `Paris.txt` and `Europe.txt` when both mention Paris. | Uses `MetadataFilters` (`ExactMatchFilter`) to scope queries to a specific package. |
| **Adding Documents** | Reloads the **entire folder** with random IDs and calls `index.insert()`, **duplicating** old chunks. | **Idempotent Upsert**: deletes old chunks for that `file_name` first, then indexes only the new/updated file. |
| **Rebuilding on Windows** | Uses `shutil.rmtree()`, which crashes with `WinError 32` when database files are open. | Drops & recreates the collection cleanly via `chroma_client.delete_collection()`. |
| **Deployment Path** | Local scripts only. | Swap 1 line (`PersistentClient` → `HttpClient`) to connect to Docker/Kubernetes ChromaDB servers. |

---

## 🏗️ RAG Architecture Overview

```mermaid
flowchart LR
    subgraph Ingestion["1. Ingestion & Indexing Pipeline"]
        Docs["Travel Brochures\n(TXT / PDF)"] --> Reader["SimpleDirectoryReader\n(attaches file_name metadata)"]
        Reader --> Splitter["SentenceSplitter\n(512 tokens, 64 overlap)"]
        Splitter --> Embed["AzureOpenAIEmbedding\n(text-embedding-3-small)"]
        Embed --> Chroma[("ChromaDB\nSQLite + HNSW Cosine")]
    end

    subgraph Retrieval["2. Query & Generation Pipeline"]
        Question["Student / User Question"] --> QEmbed["AzureOpenAIEmbedding"]
        QEmbed --> Search["Top-K Cosine Search\n+ Optional MetadataFilters"]
        Chroma --> Search
        Search --> Context["Top-3 Chunks + Citations"]
        Context --> LLM["AzureOpenAI (gpt-4o)\ntemperature = 0.0"]
        LLM --> Answer["Grounded Answer\n+ Source Scores"]
    end
```

---

## 🚀 Setup Instructions (For Students)

### 1. Create & Activate a Virtual Environment

```bash
python -m venv venv

# Windows (PowerShell / CMD)
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Azure OpenAI Credentials

Create a `.env` file in the project root (`azure-LlamaIndex-qna/.env`):

```env
AZURE_OPENAI_API_KEY=your_azure_openai_api_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-02-01
AZURE_OPENAI_DEPLOYMENT=gpt-4o
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small
```

> **Note:** Make sure `AZURE_OPENAI_DEPLOYMENT` and `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` match the exact **Deployment Names** created in your Azure AI Foundry / Azure OpenAI Studio portal.

---

## 🧑‍🏫 Step-by-Step Walkthrough (`llama-index-chromadb-rag.ipynb`)

Open `qna-quickstart-with-gpt-index/llama-index-chromadb-rag.ipynb` in VS Code or Jupyter Lab and walk students through each step:

### Step 1 — Install Dependencies
Installs `llama-index`, Azure OpenAI LLM/Embedding integrations, `chromadb`, `llama-index-vector-stores-chroma`, and `python-dotenv`.

### Step 2 — Imports, Environment Validation & Azure OpenAI Config
- Loads `.env` and **validates all 5 required Azure variables upfront** with a clear error message if any key is missing (preventing confusing stack traces mid-lab).
- Sets `temperature=0.0` on `AzureOpenAI` (`gpt-4o`) so answers stay strictly grounded in retrieved brochure text rather than hallucinating itinerary details.
- Configures `SentenceSplitter(chunk_size=512, chunk_overlap=64)` so our 4 travel brochures (`Andaman.txt`, `Europe.txt`, `Paris.txt`, `Swiss.txt`) split cleanly into **16 focused chunks**.

### Step 3 — Connect to ChromaDB & Load or Build Index
- Initializes `chromadb.PersistentClient(path="./chroma_db")`.
- Creates (or opens) the `"travel_packages"` collection configured with **cosine similarity** (`metadata={"hnsw:space": "cosine"}`), which aligns with OpenAI's normalized text embeddings.
- **Smart startup check (`chroma_collection.count() > 0`)**:
  - **First run:** Reads `../data/qna/`, generates embeddings via Azure OpenAI, and persists all chunks + metadata into `./chroma_db`.
  - **Subsequent runs:** Connects directly to the existing vectors via `VectorStoreIndex.from_vector_store(vector_store)` with **zero re-embedding API calls or cost**.

### Step 4 — Query with Source Citations
- Defines a concise `ask_rag(question, filters=None)` helper that retrieves the top 3 matching chunks (`similarity_top_k=3`).
- Runs: `"What do we do on Day 2 in Paris?"`
- **Teaching moment:** Inspecting `response.source_nodes` reveals that chunks come from **both** `Paris.txt` and `Europe.txt` because both packages include Paris! Showing source citations makes retrieval behavior transparent and debuggable.

### Step 5 — Filter by Metadata (Vector DB Superpower)
- Applies `MetadataFilters` with `ExactMatchFilter(key="file_name", value="Paris.txt")`.
- ChromaDB filters candidate vectors **at the database layer** so the LLM answers strictly from the dedicated `Paris.txt` brochure (Day 2: Guided Paris City Tour, Eiffel Tower 3rd Level, Fragonard Perfumery; check-in 15:00, check-out 09:00).

### Step 6 — Add or Update a Document (Idempotent Upsert)
- Copies `Kerala_Package.txt` into `../data/qna/`.
- Runs `chroma_collection.delete(where={"file_name": "Kerala_Package.txt"})` **before** inserting the file's chunks.
- **Teaching moment:** In the basic notebook, re-running "Add Document" re-read the entire folder and duplicated every brochure in the index. With this **delete-then-insert (upsert)** pattern, students can edit `Kerala_Package.txt` and re-run Step 6 ten times — total chunks stay cleanly at **19** (`16 + 3`).
- Queries `"What sightseeing places do we visit in Munnar?"` and cites `Kerala_Package.txt` (Eravikulam National Park, Mattupetty Dam, Echo Point, KDHP Tea Museum, Top Station).

### Step 7 — Delete a Document
- Calls `chroma_collection.delete(where={"file_name": "Kerala_Package.txt"})` and deletes the file from `../data/qna/`.
- Total chunks immediately return to **16**, and re-asking about Munnar confirms the knowledge has been removed cleanly without rebuilding the entire database.

### Step 8 — Rebuild Collection from Scratch
- Uses `chroma_client.delete_collection("travel_packages")` followed by `get_or_create_collection(...)` instead of deleting folders on disk (`shutil.rmtree`), avoiding SQLite file-lock errors on Windows and working identically against remote ChromaDB servers.

### Step 9 — Inspect ChromaDB Collection
- Calls `chroma_collection.get(include=["metadatas"])` and summarizes chunk counts per file using Python's `Counter`:
  - `Andaman.txt` → 3 chunks
  - `Europe.txt` → 6 chunks
  - `Paris.txt` → 2 chunks
  - `Swiss.txt` → 5 chunks

---

## 🌐 Industry Context: When to Use ChromaDB vs Other Vector Databases

Because LlamaIndex abstracts storage behind `StorageContext(vector_store=...)`, students can swap `ChromaVectorStore` for any enterprise vector store in ~5 lines of code:

| Vector Database | Best For | Key Strength |
| :--- | :--- | :--- |
| **ChromaDB** *(Used here)* | Local development, student labs, prototypes, small-to-medium microservices | Zero-setup `PersistentClient` (SQLite + HNSW), Apache 2.0 open source, 1-line switch to Docker `HttpClient`. |
| **Qdrant** | High-throughput open-source production workloads | Written in Rust, rich payload filtering, built-in hybrid sparse + dense search, local & cloud modes. |
| **PostgreSQL (`pgvector`)** | Teams already running Postgres on Azure / AWS | Keeps relational app tables and vector embeddings in a single ACID-compliant database. |
| **Azure AI Search** | Enterprise Azure production deployments | Native Azure RBAC/Private Link security, hybrid BM25 + vector retrieval, and built-in semantic reranker. |
