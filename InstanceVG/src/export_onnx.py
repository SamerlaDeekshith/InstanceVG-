
import torch
import torch.nn as nn
import onnx

from src.instancevg_model import InstanceVGModel


class ONNXWrapper(nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, input_ids, attention_mask):

        predictions = self.model(
            images,
            input_ids,
            attention_mask
        )

        return (
            predictions["bbox"],
            predictions["confidence"],
            predictions["spatial_attention"]
        )


def main():

    print("Device: CPU")
    print("Loading V3 model...")

    model = InstanceVGModel()

    checkpoint = torch.load(
        "models/instancevg_v3.pth",
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    wrapped_model = ONNXWrapper(model)
    wrapped_model.eval()

    print("Model loaded successfully.")

    # Dummy inputs
    images = torch.randn(1, 3, 224, 224)

    input_ids = torch.randint(
        low=0,
        high=30522,
        size=(1, 40),
        dtype=torch.long
    )

    attention_mask = torch.ones(
        (1, 40),
        dtype=torch.long
    )

    output_path = "models/instancevg_v3.onnx"

    print("Starting ONNX export...")

    with torch.no_grad():

        torch.onnx.export(
            wrapped_model,
            (images, input_ids, attention_mask),
            output_path,
            input_names=[
                "images",
                "input_ids",
                "attention_mask"
            ],
            output_names=[
                "bbox",
                "confidence",
                "spatial_attention"
            ],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False
        )

    print("ONNX export completed.")

    # Verify ONNX model
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)

    print("ONNX model verification successful.")
    print("Saved to:", output_path)


if __name__ == "__main__":
    main()
