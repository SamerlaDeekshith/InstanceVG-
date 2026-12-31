
import os
import torch
from src.instancevg_model import InstanceVGModel

# Use CPU and oneDNN quantization
torch.backends.quantized.engine = "onednn"
device = torch.device("cpu")

# Load original V3 model
print("Loading V3 model...")
model = InstanceVGModel().to(device)

checkpoint = torch.load(
    "models/instancevg_v3.pth",
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Original model loaded.")

# Apply dynamic INT8 quantization
print("Applying dynamic INT8 quantization...")

quantized_model = torch.ao.quantization.quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)

print("Quantization completed.")

# Save quantized state dictionary
output_path = "models/instancevg_v3_int8.pth"

torch.save(
    quantized_model.state_dict(),
    output_path
)

# Compare checkpoint sizes
original_size = os.path.getsize("models/instancevg_v3.pth") / (1024 * 1024)
quantized_size = os.path.getsize(output_path) / (1024 * 1024)

print("\n========== INT8 QUANTIZATION RESULTS ==========")
print(f"Original FP32 checkpoint: {original_size:.2f} MB")
print(f"INT8 checkpoint: {quantized_size:.2f} MB")
print(f"Size reduction: {(1 - quantized_size/original_size)*100:.2f}%")
print("Saved:", output_path)
