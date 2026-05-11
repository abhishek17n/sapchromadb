import os
import chromadb

# ------------------------------------------------------
# Hard-disable Chroma telemetry (same as ingest code)
# ------------------------------------------------------
os.environ["CHROMA_TELEMETRY"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "false"
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CHROMA_TELEMETRY_IMPL"] = "none"
os.environ["OTEL_TRACES_EXPORTER"] = "none"
os.environ["OTEL_METRICS_EXPORTER"] = "none"

# ------------------------------------------------------
# Chroma persistence config
# ------------------------------------------------------
CHROMA_DIR = "/home/user/projects/chromadb/chroma_db"
COLLECTION_NAME = "hf_rag_collection"

print("🔎 USING CHROMA DB DIRECTORY:", CHROMA_DIR)

# ------------------------------------------------------
# Load persistent Chroma client
# ------------------------------------------------------
client = chromadb.PersistentClient(
    path=CHROMA_DIR,
    settings=chromadb.config.Settings(
        anonymized_telemetry=False
    )
)

# ------------------------------------------------------
# Delete collection
# ------------------------------------------------------
client.delete_collection(name=COLLECTION_NAME)

print(f"✅ Collection '{COLLECTION_NAME}' deleted successfully")