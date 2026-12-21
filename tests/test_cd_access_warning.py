import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from scripts.cicd import diagnostics

NOW = 1_798_000_000  # a fixed clock so day counts do not drift
DAY = 86_400


class AccessWarningTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.kubeconfig = Path(self.directory.name) / 'kubeconfig.json'
        self.kubeconfig.write_text('must never be read', encoding='utf-8')

    def tearDown(self):
        self.directory.cleanup()

    def record(self, seconds_left, raw=None):
        # setup.ps1 writes this record with ConvertTo-Json, which PowerShell 5.1 may save with a BOM.
        text = raw if raw is not None else json.dumps(
            {'expires_at': '2027-01-10 22:46 +07:00', 'expires_unix': NOW + seconds_left})
        self.kubeconfig.with_name('kubeconfig.expiry.json').write_text(text, encoding='utf-8-sig')

    def test_no_warning_with_two_weeks_or_more_left(self):
        self.record(14 * DAY)
        self.assertEqual(diagnostics.access_warning(str(self.kubeconfig), now=NOW), '')

    def test_warns_inside_the_last_two_weeks(self):
        self.record(13 * DAY + 5)
        warning = diagnostics.access_warning(str(self.kubeconfig), now=NOW)
        self.assertIn('expires in 13 day(s)', warning)
        self.assertIn('2027-01-10 22:46 +07:00', warning)
        self.assertIn('setup.ps1 -Action CreateAccess', warning)

    def test_says_expired_after_the_deadline(self):
        self.record(-60)
        self.assertIn('expired', diagnostics.access_warning(str(self.kubeconfig), now=NOW))

    def test_missing_or_unreadable_record_never_warns_or_raises(self):
        self.assertEqual(diagnostics.access_warning(str(self.kubeconfig), now=NOW), '')
        self.assertEqual(diagnostics.access_warning(None, now=NOW), '')
        self.assertEqual(diagnostics.access_warning('', now=NOW), '')
        for raw in ('not json', '{}', '{"expires_unix": "soon"}', '[]'):
            self.record(0, raw=raw)
            self.assertEqual(diagnostics.access_warning(str(self.kubeconfig), now=NOW), '', raw)

    def test_the_kubeconfig_itself_is_never_read(self):
        self.record(3 * DAY)
        real = Path.read_text
        seen = []

        def spy(path, *args, **kwargs):
            seen.append(Path(path).name)
            return real(path, *args, **kwargs)

        with patch.object(Path, 'read_text', spy):
            diagnostics.access_warning(str(self.kubeconfig), now=NOW)
        self.assertEqual(seen, ['kubeconfig.expiry.json'])

    def test_main_adds_an_annotation_and_a_summary_line(self):
        self.record(int(5.5 * DAY) + int(diagnostics.time.time()) - NOW)
        summary = Path(self.directory.name) / 'summary.md'
        env = {'EXPECTED_COMMIT': 'a' * 40, 'GITHUB_RUN_ID': '1', 'GITHUB_RUN_ATTEMPT': '1',
               'GITHUB_STEP_SUMMARY': str(summary), 'RKE2_KUBECONFIG': str(self.kubeconfig)}
        out = io.StringIO()
        with patch.dict(os.environ, env), patch.object(diagnostics, 'report', return_value='Delivery ok\n'), \
                patch('sys.argv', ['diagnostics.py', '--outcome', 'success']), redirect_stdout(out):
            diagnostics.main()
        self.assertIn('::warning title=CD access expires soon::CD access expires in 5 day(s)', out.getvalue())
        text = summary.read_text(encoding='utf-8')
        self.assertTrue(text.startswith('Delivery ok\n'))
        self.assertIn('> **Warning:** CD access expires in 5 day(s)', text)

    def test_main_is_unchanged_without_a_near_expiry(self):
        summary = Path(self.directory.name) / 'summary.md'
        env = {'EXPECTED_COMMIT': 'a' * 40, 'GITHUB_RUN_ID': '1', 'GITHUB_RUN_ATTEMPT': '1',
               'GITHUB_STEP_SUMMARY': str(summary)}
        with patch.dict(os.environ, env), patch.dict(os.environ, {}, clear=False), \
                patch.object(diagnostics, 'report', return_value='Delivery ok\n'), \
                patch('sys.argv', ['diagnostics.py', '--outcome', 'success']), redirect_stdout(io.StringIO()):
            os.environ.pop('RKE2_KUBECONFIG', None)
            diagnostics.main()
        self.assertEqual(summary.read_text(encoding='utf-8'), 'Delivery ok\n')


if __name__ == '__main__':
    unittest.main()
