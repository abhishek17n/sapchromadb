import os
import warnings
import logging

# --------------------------------------------------
# 🔇 Disable ALL telemetry (Chroma + OpenTelemetry)
# --------------------------------------------------
os.environ["CHROMA_TELEMETRY"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "false"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CHROMA_TELEMETRY_IMPL"] = "none"
os.environ["OTEL_TRACES_EXPORTER"] = "none"
os.environ["OTEL_METRICS_EXPORTER"] = "none"

warnings.filterwarnings("ignore")
logging.getLogger("chromadb").setLevel(logging.ERROR)

import chromadb
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

CHROMA_DIR = "/home/user/projects/chromadb/chroma_db"
COLLECTION_NAME = "hf_rag_collection"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
ONNX_MODEL_PATH = "models/all-MiniLM-L6-v2.onnx"
TOP_K = 3

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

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

client = chromadb.PersistentClient(
    path=CHROMA_DIR,
    settings=chromadb.config.Settings(
        anonymized_telemetry=False
    )
)

collection = client.get_collection(name=COLLECTION_NAME)

def retrieve(query, k=TOP_K):
    return collection.query(
        query_embeddings=embed([query]),
        n_results=k
    )["documents"][0]

if __name__ == "__main__":
    # query = "What is Retrieval Augmented Generation? Asnwer in 1 line"
    query = "Is a direct connection also in line with our security guidelines  ? "
    docs = retrieve(query)

    print("\n📄 Retrieved Context:\n")
    for i, d in enumerate(docs, 1):
        print(f"{i}. {d}")