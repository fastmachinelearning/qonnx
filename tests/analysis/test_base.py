"""Test that the AnalysisPass class and its interface with ModelWrapper work correctly."""
import pytest

from pkgutil import get_data

from qonnx.analysis.base import AnalysisPass
from qonnx.core.modelwrapper import ModelWrapper


class NumberOfNodes(AnalysisPass[int]):
    def __init__(self) -> None:
        super().__init__()

    def analyze(self, model: ModelWrapper, apply_to_subgraphs: bool) -> int:
        return len(model.graph.node)


def test_analysis_pass() -> None:
    data = get_data("qonnx.data", "onnx/mnist-conv/model.onnx")
    assert data is not None
    model = ModelWrapper(data)
    result = model.analysis(NumberOfNodes())
    assert type(result) is int
    assert result != 0


def test_analysis_pass_without_subgraph_support() -> None:
    data = get_data("qonnx.data", "onnx/mnist-conv/model.onnx")
    assert data is not None
    model = ModelWrapper(data)
    with pytest.raises(AssertionError, match="does not support apply_to_subgraphs"):
        model.analysis(NumberOfNodes(), apply_to_subgraphs=True)


def test_analysis_pass_class_instead_of_instance() -> None:
    data = get_data("qonnx.data", "onnx/mnist-conv/model.onnx")
    assert data is not None
    model = ModelWrapper(data)
    with pytest.raises(TypeError, match="Pass an instance of NumberOfNodes"):
        model.analysis(NumberOfNodes)  # type: ignore[arg-type]
