"""The deploy job's own steps, identical on a Windows and on a Linux runner.

prepare  check this machine, then download and verify the release (CD not claimed yet)
claim    recheck the pinned CI, then take the deployment
deliver  verify the package again, apply it, verify the cluster

Inputs come from the step's environment, so the workflow needs no shell-specific syntax.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.cicd.diagnostics import runner_kubeconfig, transaction_folder

ENGINE = 'scripts/cicd/roles_deploy.py'
DIGEST_IMAGE = r'ghcr\.io/[a-z0-9./_-]+@sha256:[0-9a-f]{64}'
SCHEMAS = {('traffic-release/v2', 'traffic-delivery/v2'), ('traffic-release/v3', 'traffic-delivery/v3')}


class JobError(RuntimeError):
    """A sentence the person reading the run can act on."""


def python(script, *arguments, failure, capture=False):
    """Run one repository script with this interpreter; its output stays in the step log."""
    sys.stdout.flush()
    result = subprocess.run([sys.executable, '-B', script, *arguments], cwd=ROOT,
                            stdout=subprocess.PIPE if capture else None)
    if result.returncode:
        raise JobError(failure)
    return result.stdout


def find_kubectl():
    local = os.environ.get('LOCALAPPDATA')
    if local:
        installed = Path(local) / 'Programs/kubectl/kubectl.exe'
        if installed.is_file():
            return str(installed)
    found = shutil.which('kubectl')
    if not found:
        raise JobError('This runner has no kubectl on its PATH.')
    return found


def cluster_settings():
    kubeconfig = runner_kubeconfig()
    context, uid = os.environ.get('RKE2_CONTEXT'), os.environ.get('RKE2_NAMESPACE_UID')
    if not kubeconfig or not context or not uid:
        raise JobError('Set RKE2_CONTEXT, RKE2_NAMESPACE_UID and the dedicated delivery kubeconfig path.')
    if not Path(kubeconfig).is_file():
        raise JobError('The delivery kubeconfig is missing on this runner; create it as docs/guides/CICD_RKE2.md describes.')
    return kubeconfig, context, uid


def check_machine():
    """Any runner with the rke2-deploy label may take the job, so prove this one can deploy first."""
    kubectl = find_kubectl()
    kubeconfig, context, uid = cluster_settings()
    try:
        found = subprocess.run([kubectl, '--kubeconfig', kubeconfig, '--context', context, '--request-timeout=20s',
                                'get', 'namespace', 'traffic-mlops', '-o', 'jsonpath={.metadata.uid}'],
                               capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        raise JobError('This runner could not reach the cluster in time; check Tailscale on that machine.') from None
    if found.returncode:
        # kubectl's own text can name addresses and accounts, so only the kind of failure is printed.
        refused = re.search('Unauthorized|must be logged in', found.stderr)
        raise JobError('The delivery token on this runner was refused; renew it (it lives 30 days).' if refused else
                       'This runner could not read the namespace; check Tailscale on that machine and the delivery access.')
    if found.stdout.strip() != uid:
        raise JobError('The kubeconfig on this runner points to another cluster.')
    folder = transaction_folder(kubeconfig)
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError:
        raise JobError('This runner cannot record how to undo a release: neither the folder of its kubeconfig '
                       'nor its home folder is writable.') from None
    print('Runner check: kubectl, delivery access, cluster identity and the rollback record are correct.')


def current_run():
    return ['--current-run'] if os.environ.get('CURRENT_RUN') == 'true' else []


def prepare():
    check_machine()
    name = 'traffic-artifact-' + os.environ['GITHUB_RUN_ID'] + '-' + os.environ['GITHUB_RUN_ATTEMPT']
    python('scripts/cicd/prepare_artifact.py', '--run-id', os.environ['SOURCE_CI_RUN'],
           '--commit', os.environ['EXPECTED_COMMIT'], '--destination', str(Path(os.environ['RUNNER_TEMP']) / name),
           *current_run(), failure='Release preparation failed before CD claim.')


def claim():
    checked = python('scripts/cicd/github_gate.py', '--run-id', os.environ['SOURCE_CI_RUN'],
                     '--expected-commit', os.environ['EXPECTED_COMMIT'],
                     '--expected-attempt', os.environ['SOURCE_CI_ATTEMPT'], '--check-only', *current_run(),
                     failure='The selected CI must still be fully successful before CD claim.', capture=True)
    if json.loads(checked).get('eligible') is not True:
        with Path(os.environ['GITHUB_OUTPUT']).open('a', encoding='utf-8') as stream:
            stream.write('began=false\n')
        print('Release superseded before claim; no deployment transaction was started.')
        return
    python('scripts/cicd/cd_state.py', 'begin', failure='Deployment claim failed.')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def deliver(action='Apply'):
    commit, operation = os.environ['EXPECTED_COMMIT'], os.environ.get('DELIVERY_OPERATION') or 'release'
    if not re.fullmatch('[0-9a-f]{40}', commit) or operation not in {'release', 'migrate-role-runtime-v1'}:
        raise JobError('The release commit or operation is invalid.')
    kubeconfig, context, uid = cluster_settings()
    kubectl = find_kubectl()
    artifact = Path(os.environ['ARTIFACT_DIRECTORY']).resolve(strict=True)
    delivery = read(artifact / 'delivery.json')
    if delivery.get('commit') != commit or not re.fullmatch(DIGEST_IMAGE, str(delivery.get('image'))):
        raise JobError('The image/commit receipt is invalid.')
    # delivery.json is a CI receipt outside the image context. Verify the rest of the package
    # in a separate directory so no checked artifact is modified in place.
    checked = Path(os.environ['RUNNER_TEMP']) / ('traffic-release-' + uuid.uuid4().hex)
    shutil.copytree(artifact, checked, symlinks=True,
                    ignore=lambda folder, names: ['delivery.json'] if Path(folder) == artifact else [])
    python('scripts/cicd/release.py', 'Verify', '--directory', str(checked), '--commit', commit,
           failure='Release file verification failed.')
    manifest = read(checked / 'release.json')
    if manifest.get('release_id') != delivery.get('release_id'):
        raise JobError('Image receipt and release identity differ.')
    if (manifest.get('schema'), delivery.get('schema')) not in SCHEMAS:
        raise JobError('The unified engine requires a checked role release. '
                       'Recover a legacy transaction with its original controller/artifact.')
    arguments = []
    if operation == 'migrate-role-runtime-v1':
        if action == 'Apply' and os.environ.get('DELIVERY_MODE') != 'manual':
            raise JobError('Runtime migration requires the Manual gate.')
        arguments = ['--migration', 'role-runtime-v1']
    receipts = ROOT / 'results/cicd'
    receipts.mkdir(parents=True, exist_ok=True)
    journal = receipts / ('delivery-' + commit + '-' + os.environ['GITHUB_RUN_ID'] + '-' +
                          os.environ['GITHUB_RUN_ATTEMPT'] + '.json')
    arguments = ['--directory', str(checked), '--binding', str(artifact / 'delivery.json'), '--commit', commit,
                 '--journal', str(journal), '--kubectl', kubectl, '--context', context, '--namespace-uid', uid,
                 '--kubeconfig', kubeconfig, *arguments]
    python(ENGINE, action, *arguments,
           failure='Delivery operation failed. Inspect its receipt before starting another release.')
    if action == 'Apply':
        python(ENGINE, 'Verify', *arguments, failure='Post-delivery verification failed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=('prepare', 'claim', 'deliver'))
    parser.add_argument('--action', choices=('Plan', 'Apply', 'Verify', 'Rollback'), default='Apply',
                        help='deliver only: the engine operation')
    args = parser.parse_args()
    try:
        {'prepare': prepare, 'claim': claim, 'deliver': lambda: deliver(args.action)}[args.step]()
    except JobError as error:
        print(f'::error title=Deploy job, {args.step}::{error}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
