# Copyright (c) 2024 Advanced Micro Devices, Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of qonnx nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import pytest

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper
from pkgutil import get_data

import qonnx.core.onnx_exec as oxe
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.channels_last import (
    ConvertToChannelsLastAndClean,
    MoveLinearPastFork,
    RemoveConsecutiveChanFirstAndChanLastTrafos,
)
from qonnx.transformation.lower_convs_to_matmul import LowerConvsToMatMul
from qonnx.util.basic import gen_finn_dt_tensor, qonnx_make_model


def test_lower_and_channelslast_eltwiseops():
    raw_m = get_data("qonnx.data", "onnx/eltwise_chanlast_testcase.onnx")
    model = ModelWrapper(raw_m)
    iname = model.graph.input[0].name
    idt = model.get_tensor_datatype(iname)
    ishape = model.get_tensor_shape(iname)
    idict = {iname: gen_finn_dt_tensor(idt, ishape)}
    oname = model.graph.output[0].name
    expected_out = oxe.execute_onnx(model, idict)[oname]
    model = model.transform(LowerConvsToMatMul())
    model = model.transform(ConvertToChannelsLastAndClean(make_input_channels_last=False))
    expected_ops = ["Transpose", "Im2Col", "MatMul", "Mul", "Add", "Relu", "Mul", "Quant", "Transpose"]
    ops = [x.op_type for x in model.graph.node]
    assert ops == expected_ops, "Did not found expected op sequence after lowering and channels-last"
    out = oxe.execute_onnx(model, idict)[oname]
    assert np.isclose(expected_out, out, atol=1e-4).all()


@pytest.mark.parametrize("make_input_channels_last", [False, True])
@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("branch", ["silu", "repeated_input", "exposed_relu", "exposed_pool"])
def test_channelslast_shared_transpose(branch, width, make_input_channels_last):
    # Equal dimensions can hide wrong layouts. Unequal dimensions also catch shape errors.
    shape = [1, 2, 2, width]

    def tensor(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    pool = dict(kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0])
    nodes = [helper.make_node("MaxPool", ["x"], ["z"], **pool)]
    outputs = [tensor("y")]
    intermediates = []
    if branch == "silu":
        nodes.append(helper.make_node("Sigmoid", ["z"], ["gate"]))
        nodes.append(helper.make_node("Mul", ["z", "gate"], ["y"]))
        intermediates = [tensor("z"), tensor("gate")]
    elif branch == "repeated_input":
        nodes.append(helper.make_node("Add", ["z", "z"], ["y"]))
        intermediates = [tensor("z")]
    else:
        outputs.append(tensor("z"))
        if branch == "exposed_relu":
            nodes.append(helper.make_node("Relu", ["z"], ["y"]))
        else:
            nodes.append(helper.make_node("MaxPool", ["z"], ["y"], kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]))

    graph = helper.make_graph(nodes, branch, [tensor("x")], outputs, value_info=intermediates)
    model = ModelWrapper(qonnx_make_model(graph))
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) - 4
    expected = oxe.execute_onnx(model, {"x": x})
    converted = model.transform(ConvertToChannelsLastAndClean(make_input_channels_last=make_input_channels_last))
    if make_input_channels_last:
        x = x.transpose(0, 2, 3, 1)
    actual = oxe.execute_onnx(converted, {"x": x})
    assert list(actual) == list(expected)
    for name, ref in expected.items():
        np.testing.assert_allclose(actual[name], ref, atol=1e-6)


@pytest.mark.parametrize("expose_transpose", [False, True])
def test_remove_channelslast_transposes_with_multiple_consumers(expose_transpose):
    def tensor(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 2, 3, 2])

    nodes = [
        helper.make_node("Transpose", ["x"], ["cf"], perm=[0, 3, 1, 2]),
        helper.make_node("Transpose", ["cf"], ["cl"], perm=[0, 2, 3, 1]),
        helper.make_node("Relu", ["cl"], ["positive"]),
        helper.make_node("Tanh", ["cl"], ["squashed"]),
    ]
    outputs = [tensor("positive"), tensor("squashed")]
    intermediates = [helper.make_tensor_value_info("cf", TensorProto.FLOAT, [1, 2, 2, 3])]
    if expose_transpose:
        outputs.append(tensor("cl"))
    else:
        intermediates.append(tensor("cl"))
    graph = helper.make_graph(nodes, "inverse_pair", [tensor("x")], outputs, value_info=intermediates)
    model = ModelWrapper(qonnx_make_model(graph))
    inputs = {"x": np.arange(12, dtype=np.float32).reshape(1, 2, 3, 2) - 4}
    expected = oxe.execute_onnx(model, inputs)
    converted = model.transform(RemoveConsecutiveChanFirstAndChanLastTrafos())
    if not expose_transpose:
        assert not converted.get_nodes_by_op_type("Transpose")
    actual = oxe.execute_onnx(converted, inputs)
    for name, ref in expected.items():
        np.testing.assert_array_equal(actual[name], ref)


@pytest.mark.parametrize("op_type", ["Add", "Mul"])
@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize("expose", [False, True])
def test_move_linear_past_fork_requires_constant_parameter(op_type, constant, expose):
    def tensor(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [2])

    nodes = [
        helper.make_node(op_type, ["x", "w"], ["z"]),
        helper.make_node("Relu", ["z"], ["positive"]),
        helper.make_node("Tanh", ["z"], ["squashed"]),
    ]
    inputs = [tensor("x")]
    outputs = [tensor("positive"), tensor("squashed")]
    if expose:
        outputs.append(tensor("z"))
    feed = {"x": np.array([-2, 3], dtype=np.float32)}
    w = np.array([1.5, 0.5], dtype=np.float32)
    if not constant:
        inputs.append(tensor("w"))
        feed["w"] = w
    graph = helper.make_graph(
        nodes,
        "linear_fork",
        inputs,
        outputs,
        initializer=[numpy_helper.from_array(w, "w")] if constant else [],
        value_info=[] if expose else [tensor("z")],
    )
    model = ModelWrapper(qonnx_make_model(graph))
    expected = oxe.execute_onnx(model, feed)
    converted = model.transform(MoveLinearPastFork())
    checker.check_model(converted.model)
    assert len(converted.get_nodes_by_op_type(op_type)) == (len(outputs) if constant else 1)
    actual = oxe.execute_onnx(converted, feed)
    for name, ref in expected.items():
        np.testing.assert_array_equal(actual[name], ref)
