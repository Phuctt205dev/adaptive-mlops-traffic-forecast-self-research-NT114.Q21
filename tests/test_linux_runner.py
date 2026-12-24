"""The Linux deploy runner must stay isolated and hold only the limited delivery access."""
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from unittest.mock import patch

from scripts.cicd import linux_runner as runner

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / 'scripts/cicd/runner/job_guard.sh'


class LinuxRunnerTests(unittest.TestCase):
    @unittest.skipUnless(os.name == 'posix' and shutil.which('bash'), 'bash is required')
    def test_only_master_pushes_and_manual_runs_reach_the_runner(self):
        master = 'refs/heads/master'
        cases = [(runner.REPOSITORY, master, 'push', 0), (runner.REPOSITORY, master, 'workflow_dispatch', 0),
                 (runner.REPOSITORY, 'refs/pull/7/merge', 'pull_request', 1),
                 (runner.REPOSITORY, master, 'pull_request_target', 1),
                 (runner.REPOSITORY, 'refs/heads/feature', 'push', 1), (runner.REPOSITORY, 'refs/tags/master', 'push', 1),
                 ('someone/fork', master, 'push', 1), ('', '', '', 1)]
        for repository, ref, event, code in cases:
            with self.subTest(ref=ref, event=event, repository=repository):
                result = subprocess.run(['bash', str(GUARD)], capture_output=True, text=True, env={
                    'PATH': os.environ['PATH'], 'TRAFFIC_REPOSITORY': runner.REPOSITORY, 'GITHUB_REPOSITORY': repository,
                    'GITHUB_REF': ref, 'GITHUB_EVENT_NAME': event})
                self.assertEqual(result.returncode, code)
                self.assertEqual('::error' in result.stdout, bool(code))

    def test_the_container_gets_no_host_folder_and_no_extra_rights(self):
        with patch.object(runner, 'run') as run:
            runner.start(None)
        command = run.call_args.args[0]
        mounts = [command[i + 1] for i, item in enumerate(command) if item == '-v']
        self.assertEqual(mounts, [runner.HOME + ':/home/runner', runner.ACCESS + ':' + runner.FOLDER + ':ro'])
        self.assertTrue({'--cap-drop=ALL', '--security-opt=no-new-privileges', '--restart=unless-stopped'} <= set(command))
        self.assertFalse([item for item in command if 'docker.sock' in item or item in {'--privileged', '--network=host'}])
        self.assertIn('ACTIONS_RUNNER_HOOK_JOB_STARTED=/usr/local/bin/job_guard.sh',
                      (ROOT / 'scripts/cicd/runner/Dockerfile').read_text(encoding='utf-8'))

    def test_secrets_travel_through_standard_input_only(self):
        with patch.object(runner, 'run') as run, patch.object(runner.sys, 'stdin', io.StringIO('SYNTHETIC\n')):
            runner.register(runner.argparse.Namespace(name='rke2-linux'))
            runner.store('kubeconfig.json', {'token': 'SYNTHETIC'})
        for call in run.call_args_list:
            self.assertNotIn('SYNTHETIC', ' '.join(call.args[0]))
            self.assertIn('SYNTHETIC', call.kwargs['text'])

    def test_the_delivery_config_keeps_tls_checks_and_only_the_token(self):
        cluster = {'server': 'https://cluster.example:6443', 'certificate-authority-data': 'Q0E='}
        config = runner.delivery_config(cluster, 'SYNTHETIC')
        self.assertEqual(config['users'], [{'name': 'traffic-delivery', 'user': {'token': 'SYNTHETIC'}}])
        self.assertEqual(config['current-context'], 'traffic-delivery')
        for bad in ({'server': 'https://cluster.example:6443'}, {**cluster, 'insecure-skip-tls-verify': True}):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                runner.delivery_config(bad, 'SYNTHETIC')

    def test_token_expiry_is_read_from_the_token(self):
        for extra in ('', 'x', 'xx'):  # every base64 padding length
            body = base64.urlsafe_b64encode(json.dumps({'exp': 1800000000, 'n': extra}).encode()).decode().rstrip('=')
            self.assertEqual(runner.expiry('header.' + body + '.signature'), 1800000000)

    def test_access_is_checked_for_everything_the_windows_setup_checks(self):
        text = (ROOT / 'scripts/cicd/setup.ps1').read_text(encoding='utf-8')
        block = text.split('function Test-DeliveryAccess', 1)[1].split('$cli =', 1)[0]
        windows = [(verb, name, namespaced == 'true') for verb, name, namespaced in
                   re.findall(r"@\('(\w+)', '([^']+)', \$(true|false)\)", block)]
        self.assertEqual(runner.CHECKS, windows)

    def test_a_missing_permission_is_reported(self):
        cluster = json.dumps({'server': 'https://cluster.example:6443', 'certificate-authority-data': 'Q0E='})
        body = base64.urlsafe_b64encode(b'{"exp": 1800000000}').decode().rstrip('=')
        def answer(command, **options):
            return subprocess.CompletedProcess(command, 0, 'no\n' if 'configmaps' in command else 'yes\n', '')
        with patch.object(runner, 'run', side_effect=[cluster, 'h.' + body + '.s', None, None]), \
             patch.object(runner.subprocess, 'run', side_effect=answer), contextlib.redirect_stdout(io.StringIO()), \
             self.assertRaisesRegex(SystemExit, 'lacks: create configmaps'):
            runner.access(runner.argparse.Namespace(admin_kubeconfig=GUARD))


if __name__ == '__main__':
    unittest.main()
