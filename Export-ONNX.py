import importlib
import numpy as np
import onnx
import onnxruntime as ort
import torch

architecture = importlib.import_module("Model-Architecture")


def export_to_onnx(
    weights_path: str = "Heisenberg.pt",
    onnx_path: str = "Heisenberg.onnx",
    opset_version: int = 17,
) -> None:
    """Export the PyTorch ChessNet model to ONNX with dynamic batch size."""
    model = architecture.ChessNet()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()

    dummy_input = torch.randn(1, 17, 8, 8, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["board"],
        output_names=["value", "policy"],
        dynamic_axes={
            "board": {0: "batch"},
            "value": {0: "batch"},
            "policy": {0: "batch"},
        },
        dynamo=False,
    )

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print(f"Exported and validated {onnx_path}")

    verify_onnx(model, onnx_path)


def verify_onnx(model: torch.nn.Module, onnx_path: str) -> None:
    """Verify ONNX Runtime outputs match PyTorch for single and batched inputs."""
    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    session = ort.InferenceSession(onnx_path, providers=providers)
    print(f"ONNX Runtime providers: {session.get_providers()}")

    for batch_size in (1, 4):
        test_input = torch.randn(batch_size, 17, 8, 8, dtype=torch.float32)
        with torch.no_grad():
            pt_val, pt_pol = model(test_input)

        ort_val, ort_pol = session.run(
            ["value", "policy"],
            {"board": test_input.numpy()},
        )

        val_diff = float(np.max(np.abs(pt_val.numpy() - ort_val)))
        pol_diff = float(np.max(np.abs(pt_pol.numpy() - ort_pol)))
        print(f"Batch {batch_size}: max value diff = {val_diff:.2e}, max policy diff = {pol_diff:.2e}")

        if val_diff > 1e-4 or pol_diff > 1e-4:
            raise AssertionError(
                f"ONNX output mismatch for batch={batch_size}: val_diff={val_diff}, pol_diff={pol_diff}"
            )


if __name__ == "__main__":
    export_to_onnx()
