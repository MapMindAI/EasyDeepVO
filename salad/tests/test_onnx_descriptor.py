import torch

from salad.export_onnx import export
from salad.model.head import PRESETS, SaladHead
from salad.model.onnx_descriptor import OnnxDescriptor


def test_head_only_onnx_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    head = SaladHead(PRESETS["small"]).eval()
    patch_tokens, class_token = torch.randn(3, 224, 768), torch.randn(3, 768)
    path = tmp_path / "head.onnx"
    export(head, (patch_tokens[:2], class_token[:2]), path, {"run": 1})
    onnx_head = OnnxDescriptor(path, torch.device("cpu"))
    with torch.no_grad():
        expected = head(patch_tokens, class_token)
    assert onnx_head.info == {"run": 1}
    assert torch.allclose(onnx_head(patch_tokens, class_token), expected, atol=1e-5)
