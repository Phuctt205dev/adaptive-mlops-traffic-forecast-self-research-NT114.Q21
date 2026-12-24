"""The deploy job's steps must behave the same on every runner. Runs offline on the runner itself before CD is claimed."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.cicd import deploy_job as job, diagnostics

ROOT = Path(__file__).resolve().parents[1]
COMMIT, UID = 'a' * 40, 'uid-1'
IMAGE = 'ghcr.io/owner/api@sha256:' + 'b' * 64


class DeployJobTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.artifact = self.root / 'artifact'
        (self.artifact / 'sub').mkdir(parents=True)
        (self.artifact / 'sub/file.txt').write_text('x', encoding='utf-8')
        # A nested file of the same name belongs to the release and must be copied.
        (self.artifact / 'sub/delivery.json').write_text('{}', encoding='utf-8')
        self.write('release.json', schema='traffic-release/v3', release_id='r1')
        self.write('delivery.json', schema='traffic-delivery/v3', release_id='r1', commit=COMMIT, image=IMAGE)
        self.kubeconfig = self.root / 'kubeconfig.json'
        self.kubeconfig.write_text('{}', encoding='utf-8')
        self.output = self.root / 'output'
        self.environment = {
            # Empty: a real Linux runner has this variable set while these tests run on it.
            'TRAFFIC_KUBECONFIG': '', 'DELIVERY_OPERATION': '',
            'RKE2_CONTEXT': 'traffic-delivery', 'RKE2_NAMESPACE_UID': UID, 'RKE2_KUBECONFIG': str(self.kubeconfig),
            'EXPECTED_COMMIT': COMMIT, 'ARTIFACT_DIRECTORY': str(self.artifact), 'RUNNER_TEMP': str(self.root),
            'GITHUB_RUN_ID': '12', 'GITHUB_RUN_ATTEMPT': '1', 'GITHUB_OUTPUT': str(self.output),
            'SOURCE_CI_RUN': '11', 'SOURCE_CI_ATTEMPT': '2', 'CURRENT_RUN': 'true', 'DELIVERY_MODE': 'auto'}
        self.calls, self.results = [], {}

    def write(self, name, **value):
        # PowerShell and Windows editors may add a BOM.
        (self.artifact / name).write_text(json.dumps(value), encoding='utf-8-sig')

    def run_command(self, command, **options):
        self.calls.append(command)
        key = 'kubectl' if command[0] == 'kubectl' else ' '.join([Path(command[2]).name, *command[3:4]])
        code, out, err = self.results.get(key, (0, UID if key == 'kubectl' else '{"eligible": true}', ''))
        return subprocess.CompletedProcess(command, code, out, err)

    def step(self, *arguments, **environment):
        text = io.StringIO()
        with patch.dict(os.environ, {**self.environment, **environment}), \
             patch.object(job, 'ROOT', self.root), patch.object(job, 'find_kubectl', return_value='kubectl'), \
             patch.object(job.subprocess, 'run', side_effect=self.run_command), \
             patch.object(sys, 'argv', ['deploy_job.py', *arguments]), contextlib.redirect_stdout(text):
            code = job.main()
        return code, text.getvalue()

    def scripts(self):
        return [Path(c[2]).name + ' ' + c[3] for c in self.calls if c[0] != 'kubectl']

    def test_prepare_checks_the_machine_then_downloads_the_exact_release(self):
        self.assertEqual(self.step('prepare')[0], 0)
        self.assertEqual(self.calls[0][0], 'kubectl')
        self.assertEqual(self.calls[1][2:], ['scripts/cicd/prepare_artifact.py', '--run-id', '11', '--commit', COMMIT,
                                             '--destination', str(self.root / 'traffic-artifact-12-1'), '--current-run'])

    def test_a_machine_that_cannot_deploy_stops_before_the_download(self):
        cases = {'renew it': (1, '', 'error: You must be logged in to the server (Unauthorized)'),
                 'check Tailscale': (1, '', 'dial tcp 100.64.0.1:6443: i/o timeout'),
                 'another cluster': (0, 'uid-2', '')}
        for expected, result in cases.items():
            with self.subTest(expected):
                self.calls, self.results = [], {'kubectl': result}
                code, text = self.step('prepare')
                self.assertEqual((code, self.scripts()), (1, []))
                self.assertIn(expected, text)
                self.assertNotIn('100.64.0.1', text)

    def test_a_machine_that_cannot_record_how_to_undo_a_release_stops_before_the_download(self):
        # The container of the Linux runner mounts the folder of the kubeconfig read-only.
        home = self.root / 'home'
        with patch.object(diagnostics.os, 'access', return_value=False), patch.object(Path, 'home', return_value=home):
            self.assertEqual(self.step('prepare')[0], 0)
            self.assertEqual(list(home.iterdir()), [home / 'role-transactions'])
            self.assertEqual(list((home / 'role-transactions').iterdir()), [])
            self.calls = []
            (home / 'role-transactions').rmdir()
            (home / 'role-transactions').write_text('a file, so no folder can be made here', encoding='utf-8')
            code, text = self.step('prepare')
        self.assertEqual((code, self.scripts()), (1, []))
        self.assertIn('cannot record how to undo a release', text)
        self.assertNotIn(str(home), text)

    def test_the_kubeconfig_of_the_machine_wins_over_the_repository_path(self):
        code, text = self.step('prepare', RKE2_KUBECONFIG=r'D:\elsewhere\kubeconfig.json')
        self.assertEqual((code, self.calls), (1, []))
        self.assertIn('kubeconfig is missing on this runner', text)
        self.assertEqual(self.step('prepare', RKE2_KUBECONFIG=r'D:\elsewhere\kubeconfig.json',
                                   TRAFFIC_KUBECONFIG=str(self.kubeconfig))[0], 0)
        self.assertIn(str(self.kubeconfig), self.calls[0])
        with patch.dict(os.environ, {'RKE2_KUBECONFIG': 'shared', 'TRAFFIC_KUBECONFIG': ''}):
            self.assertEqual(diagnostics.runner_kubeconfig(), 'shared')

    def test_claim_rechecks_the_pinned_ci_first(self):
        self.assertEqual(self.step('claim')[0], 0)
        self.assertEqual(self.calls[0][2:], ['scripts/cicd/github_gate.py', '--run-id', '11', '--expected-commit', COMMIT,
                                             '--expected-attempt', '2', '--check-only', '--current-run'])
        self.assertEqual(self.scripts()[1], 'cd_state.py begin')

    def test_a_failed_or_superseded_ci_is_never_claimed(self):
        for result, code in (((1, '', ''), 1), ((0, '{"eligible": false}', ''), 0), ((0, '{}', ''), 0)):
            with self.subTest(result=result):
                self.calls, self.results = [], {'github_gate.py --run-id': result}
                self.output.write_text('', encoding='utf-8')
                self.assertEqual(self.step('claim')[0], code)
                self.assertEqual(self.scripts(), ['github_gate.py --run-id'])
                self.assertEqual(self.output.read_text(encoding='utf-8'), '' if code else 'began=false\n')

    def test_deliver_verifies_a_copy_then_applies_and_verifies_the_cluster(self):
        self.assertEqual(self.step('deliver')[0], 0)
        self.assertEqual(self.scripts(), ['release.py Verify', 'roles_deploy.py Apply', 'roles_deploy.py Verify'])
        copy = Path(self.calls[0][5])
        self.assertEqual(sorted(p.relative_to(copy).as_posix() for p in copy.rglob('*') if p.is_file()),
                         ['release.json', 'sub/delivery.json', 'sub/file.txt'])
        self.assertEqual(self.calls[1][4:], [
            '--directory', str(copy), '--binding', str(self.artifact.resolve() / 'delivery.json'), '--commit', COMMIT,
            '--journal', str(self.root / 'results/cicd' / f'delivery-{COMMIT}-12-1.json'), '--kubectl', 'kubectl',
            '--context', 'traffic-delivery', '--namespace-uid', UID, '--kubeconfig', str(self.kubeconfig)])
        self.assertEqual(self.calls[1][4:], self.calls[2][4:])

    def test_a_failure_stops_the_steps_after_it(self):
        for failing, reached in (('release.py Verify', 1), ('roles_deploy.py Apply', 2), ('roles_deploy.py Verify', 3)):
            with self.subTest(failing):
                self.calls, self.results = [], {failing: (1, '', '')}
                code, text = self.step('deliver')
                self.assertEqual((code, len(self.calls)), (1, reached))
                self.assertIn('::error title=Deploy job, deliver::', text)

    def test_a_package_that_does_not_match_never_reaches_the_engine(self):
        good = {'schema': 'traffic-delivery/v3', 'release_id': 'r1', 'commit': COMMIT, 'image': IMAGE}
        for change in ({'commit': 'c' * 40}, {'image': 'ghcr.io/owner/api:latest'}, {'image': IMAGE + '\n'},
                       {'release_id': 'r2'}, {'schema': 'traffic-delivery/v2'}):
            with self.subTest(change=change):
                self.calls = []
                self.write('delivery.json', **{**good, **change})
                self.assertEqual(self.step('deliver')[0], 1)
                self.assertFalse([name for name in self.scripts() if name.startswith('roles_deploy.py')])

    def test_runtime_migration_needs_the_manual_gate(self):
        migration = {'DELIVERY_OPERATION': 'migrate-role-runtime-v1'}
        self.assertEqual(self.step('deliver', **migration)[0], 1)
        self.assertNotIn('roles_deploy.py Apply', self.scripts())
        self.assertEqual(self.step('deliver', **migration, DELIVERY_MODE='manual')[0], 0)
        self.assertEqual(self.calls[-1][-2:], ['--migration', 'role-runtime-v1'])

    def test_other_engine_operations_do_not_run_the_release_verification(self):
        self.assertEqual(self.step('deliver', '--action', 'Plan')[0], 0)
        self.assertEqual(self.scripts(), ['release.py Verify', 'roles_deploy.py Plan'])

    def test_the_deploy_job_has_no_shell_or_system_specific_step(self):
        text = (ROOT / '.github/workflows/backend-deploy.yml').read_text(encoding='utf-8')
        deploy = text.split('\n  deploy:\n')[1].split('\n  record-result:\n')[0]
        self.assertIn('runs-on: [self-hosted, X64, rke2-deploy]', deploy)
        self.assertNotIn('shell:', deploy)
        commands = [line.split('run: ', 1)[1] for line in deploy.splitlines() if line.strip().startswith('run: ')]
        self.assertEqual(len(commands), 5)
        for command in commands:
            self.assertRegex(command, r'^python -B ')
            self.assertNotRegex(command, r'\$(?!\{\{)|[|&;]\s*$')


if __name__ == '__main__':
    unittest.main()
