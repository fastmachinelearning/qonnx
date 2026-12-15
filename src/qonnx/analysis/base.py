# Copyright (c) 2020 Xilinx, Inc.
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
# * Neither the name of Xilinx nor the names of its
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


"""
How to write an analysis pass for QONNX
----------------------------------------

An analysis pass traverses the graph structure and produces information about
certain properties.
Such a pass can be created in two ways:
1) Inherit from AnalysisPass and overwrite the `analyze` method
2) Write a function that takes a ModelWrapper and returns a dictionary with the analysis results.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    from qonnx.core.modelwrapper import ModelWrapper

T = TypeVar("T")


class AnalysisPass(ABC, Generic[T]):
    """Base class for analysis passes. Apply using `ModelWrapper.analysis`.
    Returns an object of type `T` as the result of analysis."""

    supports_subgraphs: bool = False

    def __init__(self) -> None:
        pass

    def __call__(self, model: "ModelWrapper", apply_to_subgraphs: bool = False) -> T:
        """Runs this pass on `model`, the same as `model.analysis(self, apply_to_subgraphs)`."""
        return model.analysis(self, apply_to_subgraphs)

    @abstractmethod
    def analyze(self, model: "ModelWrapper", apply_to_subgraphs: bool) -> T:
        """Analysis method. Receives the model and returns the pass's result.
        A pass that sets `supports_subgraphs` to True must also analyze the subgraphs
        of the model when `apply_to_subgraphs` is True.
        """
        pass
