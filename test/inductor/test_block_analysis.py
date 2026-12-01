# Owner(s): ["module: inductor"]

from unittest import mock

import sympy

import torch
from torch._inductor import config
from torch._inductor.codegen.block_analysis import BlockPatternMatcher
from torch._inductor.codegen.simd import SIMDScheduling
from torch._inductor.debug import DebugContext
from torch._inductor.dependencies import MemoryDep
from torch._inductor.graph import GraphLowering
from torch._inductor.utils import sympy_dot
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)
from torch.testing._internal.inductor_utils import dummy_graph
from torch.utils._sympy.functions import FloorDiv, Identity, ModularIndexing


# Some useful symbols
x, y = sympy.symbols("x y")


@instantiate_parametrized_tests
class BlockAnalysisTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @classmethod
    def setUpClass(cls):
        super().setUpClass()

        # Create a GraphLowering, so we can access V.graph.
        cls.graph = dummy_graph()

    @parametrize(
        "stride,symbol,expr",
        [
            (5, x, Identity(5 * x)),
            (4, y, 4 * Identity(y)),
            (3, x, Identity(3, evaluate=False) * x),
        ],
    )
    def test_affine_identity(self, stride: int, symbol: sympy.Symbol, expr: sympy.Expr):
        # Test that we can handle an identity expression in affine indexing.
        matched_stride = BlockPatternMatcher.match_affine_block_expr(expr, symbol)
        self.assertEqual(matched_stride, stride)

    @parametrize(
        "dims,strides,symbol,expr",
        [
            (
                (2, 4),
                (4, 1),
                x,
                4 * FloorDiv(Identity(x), 4) + ModularIndexing(x, 1, 4),
            ),
            (
                (3, 9),
                (5, 2),
                x,
                5 * FloorDiv(x, 9) + 2 * ModularIndexing(Identity(x), 1, 9),
            ),
            ((2, 7), (1, 1), x, Identity(FloorDiv(x, 7) + ModularIndexing(x, 1, 7))),
        ],
    )
    def test_mod_div_identity(
        self,
        dims: tuple[int],
        strides: tuple[int],
        symbol: sympy.Symbol,
        expr: sympy.Expr,
    ):
        # Test that we can handle an identity expression in modular indexing.
        numel = int(torch.prod(torch.Tensor(dims)))
        num_dims = len(dims)
        with V.set_graph_handler(self.graph):
            match_result = BlockPatternMatcher.match_mod_div_block_expr(
                expr, symbol, numel, num_dims
            )

        # Check the matched block dimensions.
        self.assertNotEqual(match_result, None)
        matched_dims, matched_strides, matched_block_index_exprs = match_result
        self.assertEqual(matched_dims, dims)
        self.assertEqual(matched_strides, strides)

    @parametrize(
        "symbol,expr,subexpr",
        [
            (x, Identity(x), x),
            (x, Identity(x + 5), x),
            (y, Identity(x + 2 * y) + 5, 2 * y),
        ],
    )
    def test_subexpr_identity(
        self,
        symbol: sympy.Symbol,
        expr: sympy.Expr,
        subexpr: sympy.Expr,
    ):
        matched_subexpr = BlockPatternMatcher.get_subexpr_involving_symbol(expr, symbol)
        self.assertEqual(matched_subexpr, subexpr)

    def test_index_with_dynamic_shapes(self):
        s0 = sympy.var("s0", integer=True)
        s1 = sympy.var("s1", integer=True)

        dims = [s1, sympy.Integer(3)]
        num_dims = len(dims)
        numel = dims[0] * dims[1]
        strides = [sympy.Integer(3) * s0, sympy.Integer(1)]
        block_index_exprs = [
            FloorDiv(y, sympy.Integer(3)),
            ModularIndexing(y, sympy.Integer(1), sympy.Integer(3)),
        ]
        index = sympy_dot(strides, block_index_exprs)

        with V.set_graph_handler(self.graph):
            match = BlockPatternMatcher.match_mod_div_block_expr(
                index, y, numel, num_dims
            )
            sizevars = V.graph.sizevars
            for expected, actual in zip((dims, strides, block_index_exprs), match):
                if not (
                    isinstance(expected, (list, tuple))
                    and isinstance(actual, (list, tuple))
                ):
                    raise AssertionError(
                        f"Expected list/tuple types, got {type(expected)} and {type(actual)}"
                    )
                for expected_expr, actual_expr in zip(expected, actual):
                    if not (
                        isinstance(expected_expr, sympy.Expr)
                        and isinstance(actual_expr, sympy.Expr)
                    ):
                        raise AssertionError(
                            f"Expected sympy.Expr types, got {type(expected_expr)} and {type(actual_expr)}"
                        )
                    self.assertTrue(
                        sizevars.statically_known_equals(
                            sizevars.remove_precomputed_replacements(expected_expr),
                            sizevars.remove_precomputed_replacements(actual_expr),
                        )
                    )

    @parametrize("constant_padding", [False, True])
    def test_nd_tilings_dynamic_padded_affine_indices(self, constant_padding: bool):
        fake_mode = FakeTensorMode(shape_env=ShapeEnv())
        base = fake_mode.from_tensor(
            torch.empty((2, 10, 9, 11), dtype=torch.bfloat16, device="cpu"),
            static_shapes=False,
        )
        with fake_mode:
            _, depth, height, width = base.shape
            padded_width = width + 2 if constant_padding else 32 * ((width + 31) // 32)
            padded = torch.empty_strided(
                base.shape,
                (depth * height * padded_width, height * padded_width, padded_width, 1),
                dtype=base.dtype,
                device="cpu",
            )
            # Center-window load pattern from max_pool3d(kernel_size=(3, 2, 3)).
            value = padded[:, ::3, ::2, ::3]
            # The base input binds size symbols used by the sliced view.
            module = make_fx(lambda base, value: value * 2, tracing_mode="fake")(
                base, value
            )
        pointwise_sizes = [dim.node.expr for dim in value.shape]
        with (
            config.patch("triton.max_tiles", 3),
            V.set_fake_mode(fake_mode),
        ):
            graph = GraphLowering(
                module, example_inputs=[base, value], shape_env=fake_mode.shape_env
            )
            with V.set_graph_handler(graph), DebugContext():
                graph.run(base, value)
                graph._update_scheduler()
                node = graph.scheduler.nodes[0]
                read = next(
                    dep for dep in node.read_writes.reads if isinstance(dep, MemoryDep)
                )
                self.assertEqual(len(read.ranges), 4)
                if not constant_padding:
                    self.assertTrue(read.index.has(FloorDiv))
                with mock.patch.object(
                    BlockPatternMatcher,
                    "match_mod_div_block_expr",
                    side_effect=AssertionError(
                        "Affine indexing unnecessarily invoked modular block matching"
                    ),
                ):
                    tilings = SIMDScheduling.get_nd_tilings(
                        [node], sympy.prod(pointwise_sizes), sympy.S.One
                    )
                channels, depth, height, width = pointwise_sizes
                self.assertEqual(
                    tilings[0],
                    SIMDScheduling.create_tiling(
                        [channels * depth, height, width], [sympy.S.One]
                    ),
                )


if __name__ == "__main__":
    run_tests()
