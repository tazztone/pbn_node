import pytest
import torch

from pbn_node.pbn_node import PaintByNumberNode


@pytest.mark.integration
def test_pbn_node_execute(sample_image_tensor):
    # sample_image_tensor is [1, 128, 128, 3]
    node = PaintByNumberNode()

    # Run execute
    result = node.execute(
        image=sample_image_tensor,
        num_colors=5,
        simplification=1.0,
        output_mode="colored",
    )

    # Verify outputs
    # io.NodeOutput is mocked as a tuple-like object in conftest
    image_out, svg_out, count_out, chart_out, preview_out, pbn_data_out = result
    assert len(pbn_data_out.frames) == 1

    assert isinstance(image_out, torch.Tensor)
    assert image_out.shape == sample_image_tensor.shape
    assert isinstance(svg_out, str)
    assert "<svg" in svg_out
    assert isinstance(count_out, int)
    assert count_out > 0
    assert isinstance(chart_out, torch.Tensor)
    assert chart_out.ndim == 4
    assert chart_out.shape[0] == 1
    assert chart_out.shape[2] == 512
    assert chart_out.shape[3] == 3
    assert isinstance(preview_out, torch.Tensor)
    assert preview_out.shape == sample_image_tensor.shape


@pytest.mark.integration
def test_pbn_node_output_modes(sample_image_tensor):
    node = PaintByNumberNode()

    for mode in ["colored", "outline", "quantized"]:
        result = node.execute(
            image=sample_image_tensor,
            num_colors=5,
            simplification=1.0,
            output_mode=mode,
        )
        assert result[0] is not None
        assert result[4] is not None
        assert result[4].shape == sample_image_tensor.shape
