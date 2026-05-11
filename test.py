import onnxruntime as ort

session = ort.InferenceSession(
    "models/all-MiniLM-L6-v2.onnx",
    providers=["CPUExecutionProvider"]
)

print("✅ ONNX model loaded successfully")