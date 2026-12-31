
from onnxruntime.quantization import (
    quantize_dynamic,
    QuantType
)
import os

input_model = "models/instancevg_v3.onnx"
output_model = "models/instancevg_v3_int8.onnx"

print("Starting ONNX INT8 quantization...")

quantize_dynamic(
    model_input=input_model,
    model_output=output_model,
    weight_type=QuantType.QInt8,
    op_types_to_quantize=["MatMul", "Gemm"]
)

original_size = os.path.getsize(input_model) / (1024 * 1024)
quantized_size = os.path.getsize(output_model) / (1024 * 1024)

print("\nQuantization completed.")
print("Original ONNX size:", round(original_size, 2), "MB")
print("INT8 ONNX size:", round(quantized_size, 2), "MB")
print(
    "Size reduction:",
    round((1 - quantized_size / original_size) * 100, 2),
    "%"
)
