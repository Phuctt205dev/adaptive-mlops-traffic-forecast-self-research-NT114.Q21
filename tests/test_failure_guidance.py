"""A failed release must say why it failed and what to do next, without leaking raw output."""
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from scripts.cicd import capacity, diagnostics, frontend_release
from scripts.cicd.deploy import ClusterOperationError, cluster_error_category

ROOT = Path(__file__).resolve().parents[1]
COMMIT = 'a' * 40
STOPPED = {'commit': COMMIT, 'guard_held': False, 'recovery_required': False,
           'preflight_only': True, 'started': False, 'patched': []}


def summary(receipt, outcome='failure', **options):
    with tempfile.TemporaryDirectory() as directory:
        if receipt is not None:
            (Path(directory) / ('delivery-' + COMMIT + '-10-1.json')).write_text(json.dumps(receipt))
        return diagnostics.report(directory, COMMIT, '10', 1, outcome, **options)


class FailureSummaryTests(unittest.TestCase):
    def test_reason_and_fix_come_first(self):
        for receipt, why, fix in (
                ({'failure_reason': 'Insufficient free memory for staged workloads on node-1: needs 3.5 GiB'},
                 'needs 3.5 GiB', 'capacity'),
                ({'cluster_failure': {'operation': 'get', 'resource': 'namespace', 'name': 'traffic-mlops', 'category': 'unauthorized'}},
                 'kubectl get on namespace/traffic-mlops failed: unauthorized', 'unauthorized'),
                ({'cluster_failure': {'operation': 'rollout', 'resource': 'deployment', 'name': 'api-next', 'category': 'rollout_timeout'}},
                 'kubectl rollout on deployment/api-next failed: rollout timeout', 'rollout'),
                ({'cluster_failure': {'operation': 'exec', 'resource': 'pod', 'name': 'api-1', 'category': 'timeout'}},
                 'kubectl exec on pod/api-1 failed: timeout', 'unreachable')):
            with self.subTest(fix=fix):
                text = summary({**STOPPED, **receipt})
                self.assertIn(why, text)
                self.assertIn(diagnostics.NEXT_STEPS[fix], text)
                self.assertIn('Re-run all jobs', text)
                self.assertLess(text.index('- Why: '), text.index('- Commit: '))

    def test_rerun_is_only_suggested_once_the_deployment_lock_is_free(self):
        held = summary({**STOPPED, 'preflight_only': False, 'started': True, 'patched': ['api-next'], 'recovery_required': True})
        for text in (held, summary(None, claimed=True)):
            self.assertIn('do not re-run yet', text)
            self.assertIn('OPERATOR CHECK REQUIRED', text)
            self.assertNotIn('Re-run all jobs', text)
        self.assertIn('Re-run all jobs', summary(None))
        self.assertIn('Re-run all jobs', summary({**STOPPED, 'preflight_only': False, 'started': True,
                                                   'patched': ['api-next'], 'rolled_back': True}))

    def test_success_and_deferral_carry_no_failure_text(self):
        done = summary({**STOPPED, 'preflight_only': False, 'started': True, 'completed': True}, 'success')
        waiting = summary({**STOPPED, 'deferred': True}, 'success')
        for text in (done, waiting):
            self.assertNotIn('- Why: ', text)
        self.assertIn('91 CD Retry', waiting)

    def test_reason_is_one_bounded_line_without_markup(self):
        text = summary({**STOPPED, 'failure_reason': 'line one\n## Fake **heading** | `x` <b>' + 'y' * 900})
        line = next(l for l in text.splitlines() if l.startswith('- Why: '))
        self.assertLess(len(line), 330)
        self.assertNotRegex(line.replace('- Why: **', '').removesuffix('**'), r'[`|<>*]')

    def test_annotation_repeats_the_reason_on_the_run_page(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / ('delivery-' + COMMIT + '-10-1.json')).write_text(
                json.dumps({**STOPPED, 'failure_reason': 'Only 5% is free'}))
            env = {'EXPECTED_COMMIT': COMMIT, 'GITHUB_RUN_ID': '10', 'GITHUB_RUN_ATTEMPT': '1'}
            output = io.StringIO()
            with patch.dict(os.environ, env, clear=True), redirect_stdout(output), \
                    patch('sys.argv', ['diagnostics.py', '--directory', directory, '--outcome', 'failure']):
                diagnostics.main()
        self.assertIn('::error title=Backend not deployed::Why: Only 5%25 is free', output.getvalue())


class FailureDetailTests(unittest.TestCase):
    def test_rollout_failure_names_the_deployment(self):
        error = ClusterOperationError(('rollout', 'status', 'deployment/api-next', '--timeout=600s'), 'rollout_timeout', 1)
        self.assertEqual((error.facts['resource'], error.facts['name']), ('deployment', 'api-next'))
        self.assertEqual(cluster_error_category('error: timed out waiting for the condition'), 'rollout_timeout')
        self.assertEqual(cluster_error_category('error: deployment "api" exceeded its progress deadline'), 'rollout_timeout')
        self.assertEqual(cluster_error_category('error dialing backend: private-token'), 'exec_transport')

    def test_capacity_error_states_node_need_and_free_amount(self):
        pod = {'containers': [{'resources': {'requests': {'cpu': '1', 'memory': '2Gi'}}}]}
        host = {'cpus': 4, 'memory_available': 1024 ** 3, 'disk_available': 100 * 1024 ** 3}
        with self.assertRaisesRegex(RuntimeError, r'on node-1: needs 2\.5 GiB .* 1\.0 GiB is free'):
            capacity.verify([], [('node-1', pod)], {'node-1': host})
        with self.assertRaisesRegex(RuntimeError, r'on node-1: needs 1\.25 CPU in total, the node has 1$'):
            capacity.verify([], [('node-1', pod)], {'node-1': {**host, 'cpus': 1}})
        with self.assertRaisesRegex(RuntimeError, r'node-1 needs 12\.5 GiB, 1\.0 GiB is free'):
            capacity.verify([], [('node-1', pod)], {'node-1': {**host, 'memory_available': 8 * 1024 ** 3, 'disk_available': 1024 ** 3}})


class RerunTests(unittest.TestCase):
    def test_rerun_failed_jobs_may_reuse_this_runs_earlier_frontend_build_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root / 'dist').mkdir(); (root / 'dist/index.html').write_text('checked')
            built = {'commit': COMMIT, 'tree': 'tree', 'config': {}, 'run_id': 1}
            frontend_release.build_manifest(root, **built, attempt=2)
            for attempt in (2, '3'):
                self.assertEqual(frontend_release.verify_build(root, **built, attempt=attempt)['commit'], COMMIT)
            for changes in ({'attempt': 1}, {'attempt': 3, 'run_id': 2}, {'attempt': 3, 'commit': 'b' * 40}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    frontend_release.verify_build(root, **{**built, **changes})
        for value in (None, '', '0', '-1', '1.0', True):
            self.assertFalse(frontend_release.built_by(value, 3))

    def test_both_image_jobs_retry_the_push_and_still_fail_when_it_never_succeeds(self):
        text = (ROOT / '.github/workflows/backend-ci.yml').read_text(encoding='utf-8')
        blocks = re.findall(r'for attempt in 1 2 3; do\n\s+if docker push "\$IMAGE"; then exit 0; fi\n.*?\n\s+exit 1\n', text, re.S)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(text.count('docker push'), 2)


if __name__ == '__main__':
    unittest.main()
