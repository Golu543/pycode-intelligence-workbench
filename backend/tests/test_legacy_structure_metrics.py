"""Regression coverage for legacy structural statistics (issue #45)."""

import ast
import unittest

from app.analyzers.scope_discovery import discover_scopes
from app.analyzers.structural_analyzer import StructuralMetricsAnalyzer
from app.analyzers.structure_analyzer import StructureAnalyzer


class TestLegacyStructureMetrics(unittest.TestCase):
    def test_all_comprehensions_match_scope_metrics(self):
        for source in (
            """def collect(values):
    return ([x for x in values], {x for x in values},
            {x: x for x in values}, (x for x in values))
""",
            """async def collect(values):
    return ([x async for x in values], {x async for x in values},
            {x: x async for x in values}, (x async for x in values))
""",
        ):
            with self.subTest(source=source):
                tree = ast.parse(source)
                before = ast.dump(tree, include_attributes=True)
                legacy, _ = StructureAnalyzer().analyze(tree)
                scope = discover_scopes(tree)[1]
                structural = StructuralMetricsAnalyzer().analyze(scope)

                self.assertEqual(legacy.comprehension_count, 4)
                self.assertEqual(legacy.comprehension_count, structural.comprehension_count)
                self.assertEqual(legacy.loop_count, 0)
                self.assertEqual(ast.dump(tree, include_attributes=True), before)

    def test_nested_async_controls_preserve_legacy_counts(self):
        tree = ast.parse(
            """async def consume(stream):
    async with stream:
        async for item in stream:
            for value in item:
                while value:
                    break
"""
        )
        legacy, _ = StructureAnalyzer().analyze(tree)
        structural = StructuralMetricsAnalyzer().analyze(discover_scopes(tree)[1])

        self.assertEqual(legacy.loop_count, 3)
        self.assertEqual(legacy.loop_count, structural.loop_count)
        self.assertEqual(legacy.for_loop_count, 2)
        self.assertEqual(legacy.while_loop_count, 1)
        # Legacy nesting includes the outer function definition; scope nesting does not.
        self.assertEqual(legacy.max_nesting_depth, 5)
        self.assertEqual(legacy.max_nesting_depth, structural.control_nesting_depth + 1)

    def test_exception_group_nesting_is_preserved(self):
        tree = ast.parse(
            """async def consume(stream):
    try:
        async for item in stream:
            pass
    except* ValueError:
        pass
"""
        )
        legacy, _ = StructureAnalyzer().analyze(tree)
        structural = StructuralMetricsAnalyzer().analyze(discover_scopes(tree)[1])

        self.assertEqual(legacy.loop_count, 1)
        self.assertEqual(legacy.max_nesting_depth, 3)
        self.assertEqual(legacy.max_nesting_depth, structural.control_nesting_depth + 1)
