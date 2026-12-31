
import torch
import numpy as np
import onnxruntime as ort

from src.instancevg_model import InstanceVGModel


def main():

    print("Loading PyTorch model...")

    model = InstanceVGModel()

    checkpoint = torch.load(
        "models/instancevg_v3.pth",
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loading ONNX model...")

    session = ort.InferenceSession(
        "models/instancevg_v3.onnx",
        providers=["CPUExecutionProvider"]
    )

    # Same input for both models
    torch.manual_seed(42)

    images = torch.randn(1, 3, 224, 224)

    input_ids = torch.randint(
        0, 30522, (1, 40), dtype=torch.long
    )

    attention_mask = torch.ones(
        (1, 40), dtype=torch.long
    )

    print("Running PyTorch inference...")

    with torch.no_grad():
        pytorch_output = model(
            images,
            input_ids,
            attention_mask
        )

    print("Running ONNX inference...")

    onnx_output = session.run(
        None,
        {
            "images": images.numpy(),
            "input_ids": input_ids.numpy(),
            "attention_mask": attention_mask.numpy()
        }
    )

    names = ["bbox", "confidence", "spatial_attention"]

    print("\nPrediction comparison:")

    for name, pytorch_value, onnx_value in zip(
        names,
        [
            pytorch_output["bbox"],
            pytorch_output["confidence"],
            pytorch_output["spatial_attention"]
        ],
        onnx_output
    ):

        pytorch_array = pytorch_value.numpy()
        difference = np.abs(pytorch_array - onnx_value)

        print("\n", name)
        print("PyTorch:", pytorch_array)
        print("ONNX:", onnx_value)
        print("Maximum absolute difference:", difference.max())
        print("Mean absolute difference:", difference.mean())

    print("\nONNX prediction test completed.")


if __name__ == "__main__":
    main()
