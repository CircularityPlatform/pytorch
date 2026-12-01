# mypy: allow-untyped-defs
import logging

import torch
from torch import Tensor
from torch._dynamo.utils import counters, is_node_meta_valid
from torch.fx.experimental.symbolic_shapes import (
    statically_known_false,
    statically_known_true,
)

from .. import config
from ..pattern_matcher import Arg, CallFunction, Match, register_graph_pattern
from ..utils import is_bf16x9_matmul, is_gpu
from .split_cat import construct_pattern_matcher_pass


aten = torch.ops.aten
log = logging.getLogger(__name__)

# TODO: need a better strategy for decomposing mm
# The following two constants are for GPU/accelerator devices
MIN_FIRST_DIMENSION_DECOMPOSITION = 10240
MAX_OTHER_DIMENSION_DECOMPOSITION = 32
# The following two constants are for CPU device only
CPU_MAX_FIRST_DIMENSION_DECOMPOSITION = 1
CPU_MAX_OTHER_DIMENSION_DECOMPOSITION = 2048

min_first_dimension_decomposition = MIN_FIRST_DIMENSION_DECOMPOSITION
max_other_dimension_decomposition = MAX_OTHER_DIMENSION_DECOMPOSITION
cpu_max_first_dimension_decomposition = CPU_MAX_FIRST_DIMENSION_DECOMPOSITION
cpu_max_other_dimension_decomposition = CPU_MAX_OTHER_DIMENSION_DECOMPOSITION
if "decompose_mm_pass" in config.post_grad_fusion_options:
    min_first_dimension_decomposition = config.post_grad_fusion_options[
        "decompose_mm_pass"
    ].get("min_first_dimension_decomposition", MIN_FIRST_DIMENSION_DECOMPOSITION)
    max_other_dimension_decomposition = config.post_grad_fusion_options[
        "decompose_mm_pass"
    ].get("max_other_dimension_decomposition", MAX_OTHER_DIMENSION_DECOMPOSITION)
    cpu_max_first_dimension_decomposition = config.post_grad_fusion_options[
        "decompose_mm_pass"
    ].get(
        "cpu_max_first_dimension_decomposition", CPU_MAX_FIRST_DIMENSION_DECOMPOSITION
    )
    cpu_max_other_dimension_decomposition = config.post_grad_fusion_options[
        "decompose_mm_pass"
    ].get(
        "cpu_max_other_dimension_decomposition", CPU_MAX_OTHER_DIMENSION_DECOMPOSITION
    )


def _decompose_mm_pass_options() -> dict:
    return config.post_grad_fusion_options.get("decompose_mm_pass", {})


def _gpu_thresholds(device_type: str) -> tuple[int, int]:
    """Resolve the GPU decomposition thresholds for ``device_type``.

    Per-device entries in ``post_grad_fusion_options["decompose_mm_pass"]
    ["gpu_threshold_overrides"][device_type]`` take precedence over the
    process-wide values (which default to the CUDA-tuned constants above).
    Resolved at call time so devices can be tuned independently in one run.
    """
    overrides = (
        _decompose_mm_pass_options()
        .get("gpu_threshold_overrides", {})
        .get(device_type, {})
    )
    return (
        overrides.get(
            "min_first_dimension_decomposition", min_first_dimension_decomposition
        ),
        overrides.get(
            "max_other_dimension_decomposition", max_other_dimension_decomposition
        ),
    )


def gpu_decomposition_disabled(device_type: str) -> bool:
    """Whether mm/bmm decomposition is opted out for ``device_type``.

    Backends that have not validated the CUDA-tuned thresholds (MPS, MTIA,
    out-of-tree PrivateUse1 devices) can opt out via
    ``post_grad_fusion_options["decompose_mm_pass"]["disable_gpu_devices"]``.
    """
    return device_type in _decompose_mm_pass_options().get("disable_gpu_devices", [])


def check_device(a: Tensor, b: Tensor, device="cuda") -> bool:
    return (a.device.type == b.device.type) and (b.device.type == device)


def check_gpu_device(a: Tensor, b: Tensor) -> bool:
    device_type = a.device.type
    return device_type == b.device.type and is_gpu(device_type)


def realize_inputs(inputs: list[torch.fx.Node]):
    for inp in inputs:
        if isinstance(inp, torch.fx.node.Node):
            inp.meta["inductor_realize_to_strides"] = True


def should_decompose_bmm(mat1, mat2) -> bool:
    if is_node_meta_valid(mat1) and is_node_meta_valid(mat2):
        mat1 = mat1.meta["val"]
        mat2 = mat2.meta["val"]
    else:
        return False
    if (
        len(mat1.shape) != 3
        or len(mat2.shape) != 3
        or is_bf16x9_matmul(mat1.device.type, mat1.dtype)
    ):
        return False
    if check_gpu_device(mat1, mat2):
        if gpu_decomposition_disabled(mat1.device.type):
            return False
        min_first, max_other = _gpu_thresholds(mat1.device.type)
        if mat1.shape[0] < min_first:
            return False
        # 2 of m, n, k must be <= max_other_dimension_decomposition
        # use bool() to deal with BooleanAtom type
        if (
            bool(mat1.shape[1] < max_other)
            + bool(mat1.shape[2] < max_other)
            + bool(mat2.shape[2] < max_other)
        ) < 2:
            return False
        return True
    elif check_device(mat1, mat2, device="cpu"):
        if config.post_grad_fusion_options["decompose_mm_pass"].get(
            "bmm_skip_dynamic_shape_dim_check", False
        ):
            return (
                statically_known_true(
                    mat1.shape[1] <= cpu_max_other_dimension_decomposition
                )
                and statically_known_true(
                    mat1.shape[2] <= cpu_max_other_dimension_decomposition
                )
                and statically_known_true(
                    mat2.shape[2] <= cpu_max_other_dimension_decomposition
                )
            )
        if (
            mat1.shape[0] <= cpu_max_first_dimension_decomposition
            and mat2.shape[0] <= cpu_max_first_dimension_decomposition
        ):
            return True
    return False


def should_decompose_mm(mat1, mat2) -> bool:
    """
    Determines whether matrix multiplication (mm) should be decomposed into pointwise operations
    based on the input matrices' metadata, shapes, device placement, and configuration options.
    Args:
        mat1: The first matrix operand. Expected to be an object with a `.meta` attribute containing
              a "val" key, or a tensor-like object with a `.shape` attribute.
        mat2: The second matrix operand. Same requirements as `mat1`.
    Returns:
        bool: True if the matrix multiplication should be decomposed according to the following logic:
            - Both inputs must have valid node metadata.
            - Both matrices must be 2-dimensional.
            - If the configuration option `skip_dynamic_shape_dim_check` is False:
                - Decomposition is only considered for statically-shaped matrices.
                - For GPU/accelerator devices: `mat1.shape[0]` must be at least `min_first_dimension_decomposition`,
                  and both dimensions of `mat2` must be less than `max_other_dimension_decomposition`.
                - For CPU devices: All relevant dimensions must be less than or equal to their respective
                  CPU decomposition thresholds.
            - If `skip_dynamic_shape_dim_check` is True:
                - Decomposition is considered for dynamic shapes as well, using a combination of
                  `statically_known_true` and `statically_known_false` checks to handle uncertainty.
                - The same dimension and device checks apply, but allow for dynamic/static uncertainty.
            - Returns False if any of the above conditions are not met.
    Notes:
        - Relies on helper functions such as `is_node_meta_valid`, `check_device`, `check_gpu_device`,
          `statically_known_true` and `statically_known_false`, as well as configuration values like
          `min_first_dimension_decomposition`, `max_other_dimension_decomposition`, etc.
        - GPU-class devices share the CUDA-tuned thresholds by default. Devices can tune
          themselves via ``post_grad_fusion_options["decompose_mm_pass"]
          ["gpu_threshold_overrides"][device_type]`` or opt out entirely via
          ``post_grad_fusion_options["decompose_mm_pass"]["disable_gpu_devices"]``;
          both are resolved at call time.
        - Designed for use in graph optimization or fusion passes where decomposing large or dynamic
          matrix multiplications can improve performance or memory usage.
    """
    if is_node_meta_valid(mat1) and is_node_meta_valid(mat2):
        mat1 = mat1.meta["val"]
        mat2 = mat2.meta["val"]
    else:
        return False
    if (
        len(mat1.shape) != 2
        or len(mat2.shape) != 2
        or is_bf16x9_matmul(mat1.device.type, mat1.dtype)
    ):
        return False
    # Per-device GPU thresholds, resolved once per call so MPS/MTIA/out-of-tree
    # devices can be tuned (or opted out) independently of CUDA/XPU.
    gpu_device_gate = check_gpu_device(mat1, mat2)
    if gpu_device_gate and gpu_decomposition_disabled(mat1.device.type):
        return False
    if gpu_device_gate:
        gpu_min_first, gpu_max_other = _gpu_thresholds(mat1.device.type)
    else:
        gpu_min_first, gpu_max_other = (
            min_first_dimension_decomposition,
            max_other_dimension_decomposition,
        )
    # case 1: we skip decompose mm if the input is dynamic shape
    if not config.post_grad_fusion_options["decompose_mm_pass"].get(
        "skip_dynamic_shape_dim_check", False
    ):
        return (
            gpu_device_gate
            and statically_known_true(mat1.shape[0] >= gpu_min_first)
            and statically_known_true(mat2.shape[0] < gpu_max_other)
            and statically_known_true(mat2.shape[1] < gpu_max_other)
        ) or (
            check_device(mat1, mat2, device="cpu")
            and statically_known_true(
                mat1.shape[0] <= cpu_max_first_dimension_decomposition
            )
            and statically_known_true(
                mat2.shape[0] <= cpu_max_other_dimension_decomposition
            )
            and statically_known_true(
                mat2.shape[1] <= cpu_max_other_dimension_decomposition
            )
        )
    # case 2: we decompose mm if the input is dynamic shape
    else:
        return (
            gpu_device_gate
            and (
                statically_known_true(mat1.shape[0] >= gpu_min_first)
                or not statically_known_false(mat1.shape[0] >= gpu_min_first)
            )
            and (
                statically_known_true(mat2.shape[0] < gpu_max_other)
                or not statically_known_false(mat2.shape[0] < gpu_max_other)
            )
            and (
                statically_known_true(mat2.shape[1] < gpu_max_other)
                or not statically_known_false(mat2.shape[1] < gpu_max_other)
            )
        ) or (
            check_device(mat1, mat2, device="cpu")
            and (
                statically_known_true(
                    mat1.shape[0] <= cpu_max_first_dimension_decomposition
                )
                or not statically_known_false(
                    mat1.shape[0] <= cpu_max_first_dimension_decomposition
                )
            )
            and (
                statically_known_true(
                    mat2.shape[0] <= cpu_max_other_dimension_decomposition
                )
                or not statically_known_false(
                    mat2.shape[0] <= cpu_max_other_dimension_decomposition
                )
            )
            and (
                statically_known_true(
                    mat2.shape[1] <= cpu_max_other_dimension_decomposition
                )
                or not statically_known_false(
                    mat2.shape[1] <= cpu_max_other_dimension_decomposition
                )
            )
        )


def print_decompose_pattern(match: Match, inputs: list[torch.fx.Node]):
    node = match.nodes[-1]
    log.debug(
        "Decompose %s with input shape: %s",
        node.target,
        ", ".join(
            str(input.meta["val"].shape) if "val" in input.meta else "None"
            for input in inputs
        ),
    )


@register_graph_pattern(
    CallFunction(aten.bmm, Arg(), Arg()),
    pass_dict=construct_pattern_matcher_pass("decompose_mm_pass"),
)
def decompose_bmm(match: Match, mat1: torch.fx.Node, mat2: torch.fx.Node):
    def repl(mat1, mat2):
        return torch.sum(mat1[:, :, :, None] * mat2[:, None, :, :], dim=-2).to(
            mat1.dtype
        )

    if should_decompose_bmm(mat1, mat2):
        counters["inductor"]["decompose_bmm"] += 1
        # pyrefly: ignore [bad-argument-type]
        match.replace_by_example(repl, [mat1, mat2])
        print_decompose_pattern(match, [mat1, mat2])
        realize_inputs([mat1, mat2])
    return


@register_graph_pattern(
    # The matcher drops kwargs a pattern doesn't declare; pin beta/alpha to what repl computes
    CallFunction(aten.addmm, Arg(), Arg(), Arg(), beta=1, alpha=1),
    pass_dict=construct_pattern_matcher_pass("decompose_mm_pass"),
)
def decompose_addmm(
    match: Match,
    mat1: torch.fx.Node,
    mat2: torch.fx.Node,
    mat3: torch.fx.Node,
):
    def repl(mat1, mat2, mat3):
        return (
            torch.sum(mat2[:, :, None] * mat3[None, :, :], dim=-2).to(mat2.dtype) + mat1
        )

    if should_decompose_mm(mat2, mat3):
        counters["inductor"]["decompose_addmm"] += 1
        # pyrefly: ignore [bad-argument-type]
        match.replace_by_example(repl, [mat1, mat2, mat3])
        print_decompose_pattern(match, [mat1, mat2, mat3])
        realize_inputs([mat1, mat2, mat3])
    return


@register_graph_pattern(
    CallFunction(aten.mm, Arg(), Arg()),
    pass_dict=construct_pattern_matcher_pass("decompose_mm_pass"),
)
def decompose_mm(
    match: Match,
    mat1: torch.fx.Node,
    mat2: torch.fx.Node,
):
    def repl(mat1, mat2):
        return torch.sum(mat1[:, :, None] * mat2[None, :, :], dim=-2).to(mat1.dtype)

    if should_decompose_mm(mat1, mat2):
        counters["inductor"]["decompose_mm"] += 1
        # pyrefly: ignore [bad-argument-type]
        match.replace_by_example(repl, [mat1, mat2])
        print_decompose_pattern(match, [mat1, mat2])
        realize_inputs([mat1, mat2])
    return
