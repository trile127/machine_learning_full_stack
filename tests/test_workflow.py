import unittest
from unittest.mock import patch

from fleetwatch import workflow
from fleetwatch.release import check_batch, flag_engines


class WorkflowTests(unittest.TestCase):
    def test_invalid_requests_do_not_open_runs(self):
        with patch.object(workflow, "setup_tracking") as setup:
            for models in ([], ["FD001", "FD001"], ["FD005"]):
                with self.assertRaises(ValueError):
                    workflow.prepare("test", models, 30, "")
            with self.assertRaises(ValueError):
                workflow.prepare("test", ["combined"], -1, "")
            setup.assert_not_called()

    def test_failed_test_does_not_produce_partial_comparison(self):
        plan = {"parent_id": "example", "models": ["combined"], "horizon": 30}
        with (
            patch.object(workflow, "setup_tracking"),
            patch.object(workflow.mlflow, "start_run") as start,
            patch.object(workflow, "comparison_report") as render,
        ):
            with self.assertRaisesRegex(RuntimeError, "Missing test results"):
                workflow.compare("test", plan, {"combined": None})
            render.assert_not_called()
            self.assertIs(start.return_value.__exit__.call_args.args[0], RuntimeError)

    def test_practice_threshold_and_validation(self):
        self.assertEqual(flag_engines({"a": 0.3, "b": 0.299}, 0.3), ["a"])
        with self.assertRaises(ValueError):
            check_batch("[]")
        with self.assertRaises(ValueError):
            flag_engines({"a": 0.3}, 1.1)
