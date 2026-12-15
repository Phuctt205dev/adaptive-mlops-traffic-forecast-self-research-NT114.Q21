"""Training Monitor history with reasons (K2 block 3, question 6.2).

Before: the monitor showed only unfinished, undismissed runs, so after Dismiss the screen was
empty and earlier failures said only "Training failed" or "Kaggle could not execute the job".
Now the response also carries the region's last runs, kept after Dismiss, with the failed part
and the stored technical facts (no exception text) so the page can say why and what to do.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.app.api.routes import training_monitor as route
from backend.app.db.models import Region
from backend.app.services import training_execution as service
import tests.test_training_execution as base


class TrainingHistoryTests(unittest.TestCase):
    setUp = base.TrainingExecutionTests.setUp
    claim = base.TrainingExecutionTests.claim

    def fail_tree_with_provider_facts(self):
        attempt = self.claim()
        record = service.execution(self.db, self.run.id)
        branches = dict(record.branches_json)
        branches["tree"] = {**branches["tree"], "provider": {
            "last_failure": {"operation": "terminal_events", "category": "ml_execution_failed", "http_status": None},
            "failure_diagnostic": {"error_type": "ValueError", "source": "pipeline.py", "line": 232,
                                   "final_source": "pipeline.py", "final_line": 232}}}
        record.branches_json = branches
        self.db.commit()
        service.fail_run(self.db, self.run.id, "tree", attempt)
        service.acknowledge_stop(self.db, self.run.id, "tree", attempt, stopped=True, cleaned=True)

    def test_failed_run_stays_in_history_after_dismiss_with_its_facts(self):
        self.fail_tree_with_provider_facts()
        service.dismiss_error(self.db, self.run.id)
        self.assertEqual(service.visible_runs(self.db, self.region.id), [])
        [item] = service.run_history(self.db, self.region.id)
        self.assertEqual(item["state"], "failed")
        self.assertTrue(item["dismissed"])
        self.assertEqual(item["error_code"], "training_failed")
        self.assertEqual(item["error_message"], "Training failed. The remaining work in this run was stopped.")
        self.assertEqual(item["failure"], {"branch": "tree", "operation": "terminal_events",
                                           "category": "ml_execution_failed", "http_status": None,
                                           "error_type": "ValueError", "source": "pipeline.py", "line": 232})
        self.assertEqual(item["dataset"], "probe.csv")

    def test_cancelled_run_does_not_keep_saying_it_waits(self):
        attempt = self.claim()
        service.request_cancel(self.db, self.run.id)
        record = service.execution(self.db, self.run.id)
        service.acknowledge_stop(self.db, self.run.id, "tree", attempt, stopped=True, cleaned=True)
        record.error_message = service.ERROR_MESSAGES["admin_cancelled"]   # rows saved before the wording fix
        self.db.commit()
        [item] = service.run_history(self.db, self.region.id)
        self.assertEqual(item["state"], "cancelled")
        self.assertEqual(item["error_message"], "Cancelled by the administrator.")
        self.assertIsNone(item["failure"])

    def test_running_and_other_regions(self):
        self.claim()
        other = Region(name="Other", latitude="1", longitude="1", timezone="UTC")
        self.db.add(other)
        self.db.commit()
        [item] = service.run_history(self.db, self.region.id)
        self.assertEqual(item["state"], "running")
        self.assertIsNone(item["error_code"])
        self.assertEqual(service.run_history(self.db, other.id), [])

    def test_monitor_route_adds_history_and_keeps_items(self):
        self.fail_tree_with_provider_facts()
        with patch.object(route, "get_settings", return_value=SimpleNamespace(training_control_enabled=True)):
            body = route.monitor(self.region.id, db=self.db)
        self.assertEqual(len(body["items"]), 1)
        self.assertEqual(body["history"][0]["training_run_id"], str(self.run.id))
        with patch.object(route, "get_settings", return_value=SimpleNamespace(training_control_enabled=False)):
            self.assertEqual(route.monitor(self.region.id, db=self.db), {"items": [], "enabled": False, "history": []})


if __name__ == "__main__":
    unittest.main()
