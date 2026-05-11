import os
os.environ["CHROMA_TELEMETRY"] = "false"

import warnings
warnings.filterwarnings("ignore")

import chromadb
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

# ✅ Hard-disable Chroma telemetry (all variants)

os.environ["CHROMA_TELEMETRY"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "false"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CHROMA_TELEMETRY_IMPL"] = "none"   # ✅ THIS IS THE KEY
os.environ["OTEL_TRACES_EXPORTER"] = "none"
os.environ["OTEL_METRICS_EXPORTER"] = "none"


# ======================================================
# CANONICAL PERSISTENCE LOCATION (ABSOLUTE PATH)
# ======================================================
CHROMA_DIR = "/home/user/projects/chromadb/chroma_db"
COLLECTION_NAME = "hf_rag_collection"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ONNX_MODEL_PATH = "models/all-MiniLM-L6-v2.onnx"

print("🔎 USING CHROMA DB DIRECTORY:", CHROMA_DIR)

# ------------------------------------------------------
# Load tokenizer (NO torch)
# ------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ------------------------------------------------------
# Load ONNX model
# ------------------------------------------------------
session = ort.InferenceSession(
    ONNX_MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

def embed(texts):
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="np"
    )
    outputs = session.run(None, dict(inputs))
    return np.mean(outputs[0], axis=1).tolist()

# ------------------------------------------------------
# Load documents
# ------------------------------------------------------
with open("data/docs.txt", "r") as f:
    documents = [line.strip() for line in f if line.strip()]

embeddings = embed(documents)
print(f"✅ Generated {len(embeddings)} embeddings")

# ------------------------------------------------------
# ✅✅✅ THIS IS THE CRITICAL CHANGE ✅✅✅
# ------------------------------------------------------
client = chromadb.PersistentClient(
    path=CHROMA_DIR,
    settings=chromadb.config.Settings(
        anonymized_telemetry=False
    )
)

# ------------------------------------------------------
# Create / load collection
# ------------------------------------------------------
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"source": "ingest"}
)

collection.add(
    documents=documents,
    embeddings=embeddings,
    ids=[f"doc_{i}" for i in range(len(documents))]
)

print(f"✅ Collection '{COLLECTION_NAME}' contains {collection.count()} documents")
print("✅ Ingestion finished and PERSISTED TO DISK ✅")