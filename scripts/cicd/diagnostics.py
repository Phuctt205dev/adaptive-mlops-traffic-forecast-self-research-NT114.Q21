"""Bounded, allowlisted failure facts; never upload raw logs/spec/env."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.cicd.cd_state import closed_receipt

IDENTIFIER = re.compile(r'[A-Za-z0-9_.-]{1,253}')


def identifier(value):
    return value if isinstance(value, str) and IDENTIFIER.fullmatch(value) else 'unknown'


def log_facts(raw):
    errors, frames = [], []
    for line in raw.splitlines():
        match = re.match(r'^([A-Za-z_][A-Za-z_0-9]{0,70}(?:Error|Exception))(?::|$)', line.strip())
        if match and match[1] not in errors:
            errors.append(match[1])
        match = re.search(r'File "[^"\r\n]*[/\\]([A-Za-z_][A-Za-z_0-9]{0,90}\.py)", line ([0-9]{1,6})', line)
        if match:
            frames.append({'file': match[1], 'line': int(match[2])})
    return {'error_types': errors[-8:], 'frames': frames[-10:]}


def collect(cluster, deployments, *, budget=12, clock=time.monotonic):
    deadline = clock() + budget
    result = {'schema': 'traffic-delivery-diagnostics/v1', 'pods': [], 'unavailable': [], 'raw_logs_included': False}
    def read(*args, json_output=True):
        remaining = deadline - clock()
        if remaining <= 0:
            raise TimeoutError('Diagnostic budget exhausted.')
        return cluster.call(*args, timeout=min(remaining, 4), json_output=json_output)
    try:
        pods = read('get', 'pods', '-o', 'json')['items']
    except Exception:
        result['unavailable'].append('pod_status')
        return result
    # Last changed deployment first: it is usually the failed rollout.
    names = list(reversed(deployments))
    for name in names:
        for pod in pods:
            metadata, status = pod.get('metadata', {}), pod.get('status', {})
            if not metadata.get('name', '').startswith(name + '-'):
                continue
            item = {'deployment': identifier(name), 'pod': identifier(metadata.get('name')),
                    'phase': identifier(status.get('phase')), 'containers': []}
            for entry in [*status.get('initContainerStatuses', []), *status.get('containerStatuses', [])]:
                state = entry.get('state', {})
                waiting, terminated = state.get('waiting', {}), state.get('terminated', {})
                previous = entry.get('lastState', {}).get('terminated', {})
                info = {'name': identifier(entry.get('name')), 'ready': entry.get('ready') is True,
                        'restarts': entry.get('restartCount', 0),
                        'waiting_reason': identifier(waiting.get('reason')) if waiting else None,
                        'termination_reason': identifier(terminated.get('reason')) if terminated else None,
                        'exit_code': terminated.get('exitCode'), 'previous_exit_code': previous.get('exitCode')}
                if waiting or terminated or not info['ready']:
                    for prior in (False, True):
                        if prior and not entry.get('restartCount'):
                            continue
                        try:
                            args = ['logs', metadata['name'], '-c', entry['name'], '--tail=120', '--limit-bytes=32768']
                            if prior:
                                args.append('--previous')
                            info['previous_log' if prior else 'log'] = log_facts(read(*args, json_output=False))
                        except Exception:
                            result['unavailable'].append(item['pod'] + '/' + info['name'] + ('/previous' if prior else '/current'))
                item['containers'].append(info)
            result['pods'].append(item)
    return result


def plain(value, limit=300):
    """One bounded line of the engine's own error text, without markup characters."""
    return re.sub(r'[`|<>*\[\]]', '', ' '.join(str(value).split()))[:limit]


def failure_reason(receipt):
    """Why the engine stopped, in one sentence; '' when it left no reason."""
    facts = receipt.get('cluster_failure')
    if isinstance(facts, dict) and facts:
        target = '/'.join(identifier(facts[k]) for k in ('resource', 'name') if facts.get(k))
        return ('kubectl ' + identifier(facts.get('operation')) + (' on ' + target if target else '') +
                ' failed: ' + identifier(facts.get('category')).replace('_', ' '))
    return plain(receipt.get('failure_reason') or '')


NEXT_STEPS = {
    'unauthorized': 'The cluster access token was refused; it lives 30 days and has probably expired. Renew it on the '
                    'machine that ran this job (docs/guides/CICD_RKE2.md, "Gia hạn").',
    'forbidden': 'The delivery account lacks a permission. The cluster owner compares it with '
                 'kubectl diff -f deployment/rke2/delivery-rbac.yaml.',
    'unreachable': 'The runner could not reach the cluster. Check Tailscale on that machine and that the nodes are up.',
    'rollout': 'New pods did not become ready in time. Start from the pod table below, then read the logs of that pod.',
    'capacity': 'A release runs old and new pods side by side for a while. Free resources on the named node first.',
}


def next_step(receipt):
    facts = receipt.get('cluster_failure') if isinstance(receipt.get('cluster_failure'), dict) else {}
    category, reason = facts.get('category'), str(receipt.get('failure_reason') or '')
    if category in ('unauthorized', 'forbidden'):
        return NEXT_STEPS[category]
    if facts.get('operation') == 'rollout':
        return NEXT_STEPS['rollout']
    if category in {'timeout', 'process_timeout', 'connection', 'server_unavailable', 'exec_transport'}:
        return NEXT_STEPS['unreachable']
    if reason.startswith(('Insufficient free memory', 'Staging CPU requests', 'A serving node lacks')):
        return NEXT_STEPS['capacity']
    return ''


def report(directory, commit, run_id, attempt, outcome, *, claimed=False):
    if not re.fullmatch('[0-9a-f]{40}', commit) or not run_id.isdigit() or not str(attempt).isdigit():
        raise ValueError('Invalid report identity.')
    root = Path(directory)
    journal = root / ('delivery-' + commit + '-' + run_id + '-' + str(attempt) + '.json')
    receipt = json.loads(journal.read_text(encoding='utf-8-sig')) if journal.is_file() else {}
    if receipt and receipt.get('commit') != commit:
        raise ValueError('Receipt belongs to another release.')
    success = outcome == 'success' and receipt.get('completed') is True
    if receipt.get('rolled_back') and not receipt.get('guard_held') and not receipt.get('recovery_required'):
        recovery = 'SUCCEEDED: previous specification restored'
    elif success:
        recovery = 'NOT NEEDED'
    elif not receipt and claimed:
        recovery = 'OPERATOR CHECK REQUIRED'
    elif not receipt.get('started') and not receipt.get('patched'):
        recovery = 'NOT NEEDED: no cluster change was recorded'
    else:
        recovery = 'OPERATOR CHECK REQUIRED'
    lines = ['## Backend deployment: ' + ('DEFERRED: waiting for idle training; not deployed' if receipt.get('deferred') else 'SUCCEEDED' if success else 'SKIPPED' if outcome == 'skipped' else 'FAILED'),
             '']
    if receipt.get('deferred'):
        lines.append('- Next: when training has finished, run **91 CD Retry**. A newer push also releases this commit.')
    elif not success and outcome != 'skipped':
        why, step = failure_reason(receipt), next_step(receipt)
        lines.append('- Why: **' + (why or 'the deployment engine left no reason; open the first red step above') + '**')
        if step:
            lines.append('- Fix: ' + step)
        # The same rule cd_state.finish uses to give the deployment lock back: without it a re-run is refused.
        unlocked = closed_receipt(receipt, {'commit': commit}) if receipt else not claimed
        lines.append('- Then: ' + (
            '**90 CD Control** = Manual, then **Re-run all jobs** in this run (not "failed jobs"), approve it, '
            'and switch **90 CD Control** back to Auto.' if unlocked else
            'do not re-run yet. Check the recovery first (docs/guides/CD_MODES.md).'))
    lines += ['- Commit: `' + commit + '`', '- Recovery: **' + recovery + '**',
             '- Evidence retention: 30 days (sanitized receipt/diagnostics artifact).']
    stopped = receipt.get('rollback_failure')
    if isinstance(stopped, dict) and receipt.get('recovery_required'):
        lines.append('- Recovery stopped because: **' + (plain(stopped.get('reason')) or 'no reason was left') + '**')
    if receipt.get('failed_phase') or receipt.get('phase'):
        lines.append('- Phase: `'+identifier(receipt.get('failed_phase') or receipt.get('phase'))+'`')
    if receipt.get('components'):
        lines += ['', '| Component | Action | Reason |', '| --- | --- | --- |']
        for item in receipt['components']:
            lines.append('| '+identifier(item.get('component'))+' | '+identifier(item.get('action'))+' | '+identifier(item.get('reason'))+' |')
    inventory=receipt.get('restore_inventory')
    if inventory:
        fields=('files','bytes','max_files','max_bytes')
        if all(type(inventory.get(k)) is int for k in fields):
            lines += ['', '- Restore inventory: '+str(inventory['files'])+' files / '+str(inventory['bytes'])+' bytes; '
                      'limits '+str(inventory['max_files'])+' files / '+str(inventory['max_bytes'])+' bytes. '
                      +('Full listing.' if inventory.get('complete') is True else 'Observed lower bound; listing stopped at budget.')]
    execution=receipt.get('execution_failure',{})
    if execution:
        lines.append('- Runtime operation: `'+identifier(execution.get('container') or execution.get('workload'))+
                     '`; '+identifier(execution.get('error_type')))
    recovery_execution=receipt.get('recovery_execution_failure',{})
    if recovery_execution:
        lines.append('- Recovery runtime operation: `'+identifier(recovery_execution.get('container') or recovery_execution.get('workload'))+
                     '`; '+identifier(recovery_execution.get('error_type')))
    failure=receipt.get('probe_failure',{})
    if failure:
        line='- Read-only check: **'+identifier(failure.get('target'))+' / '+identifier(failure.get('endpoint'))+'**'
        status=failure.get('http_status')
        if type(status) is int and 100<=status<=599:line+=' (HTTP '+str(status)+')'
        lines.append(line+'; '+identifier(failure.get('error_type')))
    image = receipt.get('image', '')
    if isinstance(image, str) and re.fullmatch(r'ghcr\.io/[a-z0-9._/-]+@sha256:[a-f0-9]{64}', image):
        lines.append('- Image: `' + image + '`')
    diagnostic = journal.with_suffix('.diagnostics.json')
    if diagnostic.is_file():
        data = json.loads(diagnostic.read_text(encoding='utf-8'))
        lines += ['', '| Pod | Container | State | Exit | Error types |', '|---|---|---|---|---|']
        for pod in data.get('pods', []):
            for container in pod.get('containers', []):
                if container.get('ready') and not container.get('waiting_reason') and container.get('exit_code') is None:
                    continue
                reason = container.get('waiting_reason') or container.get('termination_reason') or 'NotReady'
                errors = [*container.get('log', {}).get('error_types', []), *container.get('previous_log', {}).get('error_types', [])]
                exit_code = container.get('exit_code') if container.get('exit_code') is not None else container.get('previous_exit_code')
                lines.append('| ' + identifier(pod.get('pod')) + ' | ' + identifier(container.get('name')) +
                             ' | ' + identifier(reason) + ' | ' + str(exit_code) +
                             ' | ' + ', '.join(identifier(e) for e in errors) + ' |')
        if data.get('unavailable'):
            lines += ['', 'Some evidence was unavailable; collection never delays rollback beyond its short budget.']
    elif not success:
        lines += ['', 'Detailed pod evidence was unavailable. Use the failed step and the saved receipt; do not replay Apply blindly.']
    return '\n'.join(lines) + '\n'


# The delivery token lives 30 days (setup.ps1 -Action CreateAccess, --duration=720h). Two weeks of
# notice on every run lets whichever dev releases ask the user to renew it before releases fail.
ACCESS_WARNING_DAYS = 14


RENEW_ACCESS = ('(Windows runner: scripts/cicd/setup.ps1 -Action CreateAccess; '
                'Linux runner: scripts/cicd/linux_runner.py access).')


def runner_kubeconfig():
    """Delivery kubeconfig of this machine: its own setting wins over the repository-wide path."""
    return os.environ.get('TRAFFIC_KUBECONFIG') or os.environ.get('RKE2_KUBECONFIG')


def transaction_folder(kubeconfig):
    """Where a release records how to undo each change before making it: beside the private kubeconfig.

    The container of the Linux runner mounts that folder read-only. There it is the runner's own home
    folder, a volume that outlives the container.
    """
    beside = Path(kubeconfig).resolve().parent
    return (beside if os.access(beside, os.W_OK) else Path.home()) / 'role-transactions'


def access_warning(kubeconfig, *, now=None):
    """Warning text when the delivery token is near expiry, else ''.

    Reads only kubeconfig.expiry.json, the non-secret record the runner setup writes next to the
    kubeconfig; never the kubeconfig itself. A missing or unreadable record yields no warning.
    """
    if not kubeconfig:
        return ''
    try:
        record = json.loads(Path(kubeconfig).with_name('kubeconfig.expiry.json').read_text(encoding='utf-8-sig'))
        expires = float(record['expires_unix'])
    except (OSError, ValueError, KeyError, TypeError):
        return ''
    days = int((expires - (time.time() if now is None else now)) // 86400)
    if days >= ACCESS_WARNING_DAYS:
        return ''
    when = re.sub(r'[^0-9A-Za-z :+-]', '', str(record.get('expires_at', '')))[:40]
    if days < 0:
        return (f'CD access expired ({when}). Releases fail until the user renews it '
                + RENEW_ACCESS)
    return (f'CD access expires in {days} day(s) ({when}). Ask the user to renew it before then '
            + RENEW_ACCESS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', default='results/cicd')
    parser.add_argument('--outcome', required=True, choices=('success', 'failure', 'cancelled', 'skipped'))
    args = parser.parse_args()
    outcome = args.outcome
    if outcome == 'skipped' and not (os.environ.get('CLAIM_BEGAN') == 'false' and os.environ.get('CLAIM_OUTCOME') == 'success'):
        outcome = 'failure'
    text = report(args.directory, os.environ['EXPECTED_COMMIT'], os.environ['GITHUB_RUN_ID'],
                  os.environ['GITHUB_RUN_ATTEMPT'], outcome, claimed=os.environ.get('CLAIM_BEGAN') == 'true')
    warning = access_warning(runner_kubeconfig())
    if warning:
        print(f'::warning title=CD access expires soon::{warning}')
        text += f'\n> **Warning:** {warning}\n'
    print(text)
    if '## Backend deployment: DEFERRED' in text:
        print('::warning title=Backend not deployed yet::Training is running. When it has finished, run "91 CD Retry".')
    if '## Backend deployment: FAILED' in text:
        facts = [line[2:].replace('**', '') for line in text.splitlines() if line.startswith(('- Why: ', '- Fix: '))]
        print('::error title=Backend not deployed::' + ' '.join(facts).replace('%', '%25'))
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with Path(os.environ['GITHUB_STEP_SUMMARY']).open('a', encoding='utf-8') as stream:
            stream.write(text)


if __name__ == '__main__':
    main()
