"""Deploy runner on a Linux machine, inside a container.

build     build the runner image
access    create a 30-day token for the limited traffic-delivery account and store it for the runner
register  register with GitHub; the registration token is read from standard input
start     start the runner; Docker starts it again after a reboot
status    show the container and when the cluster access expires
stop      stop the runner (not while a release is running)

The container sees neither the home directory nor the administrator kubeconfig. The
administrator kubeconfig is used once, by `access`, to ask the cluster for the token.
"""
import argparse
import base64
from datetime import datetime
import getpass
import json
from pathlib import Path
import subprocess
import sys

CONTEXT = Path(__file__).resolve().parent / 'runner'
REPOSITORY = 'Phuctt205dev/adaptive-mlops-traffic-forecast-self-research-NT114.Q21'
IMAGE, CONTAINER = 'traffic-deploy-runner:local', 'traffic-deploy-runner'
HOME, ACCESS = 'traffic-deploy-runner-home', 'traffic-deploy-runner-access'
FOLDER = '/run/traffic-delivery'
KUBECTL = ('v1.36.3', 'ebbd080e7c2e275093b55915722043257eb24004363e20acb3c4d71919f88336')
LOCKED = ['--cap-drop=ALL', '--security-opt=no-new-privileges', '--pids-limit=512', '--memory=2g']
# What a release does with this access (the list setup.ps1 checks on Windows).
CHECKS = [('get', 'namespace/traffic-mlops', False), ('patch', 'deployment/traffic-api', True),
          ('patch', 'deployment/api-next', True), ('patch', 'deployment/tree-next', True),
          ('patch', 'deployment/neural-next', True), ('patch', 'service/traffic-api', True),
          ('get', 'endpoints/api-preview', True), ('create', 'configmaps', True), ('create', 'jobs.batch', True)]


def run(arguments, *, text=None, capture=False, timeout=900):
    result = subprocess.run(arguments, input=text, text=True, timeout=timeout,
                            stdout=subprocess.PIPE if capture else None)
    if result.returncode:
        # Never the arguments: they are long and could carry private values one day.
        raise SystemExit('Failed: ' + ' '.join(arguments[:2]) + ' (see the message above).')
    return result.stdout


def build(_):
    run(['docker', 'build', '--tag', IMAGE, '--build-arg', 'KUBECTL_VERSION=' + KUBECTL[0],
         '--build-arg', 'KUBECTL_SHA256=' + KUBECTL[1], str(CONTEXT)])


def expiry(token):
    payload = token.split('.')[1]
    return int(json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))['exp'])


def delivery_config(cluster, token):
    if set(cluster) - {'server', 'certificate-authority-data', 'tls-server-name'} or not cluster.get('certificate-authority-data'):
        raise SystemExit('The cluster entry must have an embedded CA and no TLS exceptions.')
    name = 'traffic-delivery'
    return {'apiVersion': 'v1', 'kind': 'Config', 'current-context': name,
            'clusters': [{'name': 'rke2', 'cluster': cluster}], 'users': [{'name': name, 'user': {'token': token}}],
            'contexts': [{'name': name, 'context': {'cluster': 'rke2', 'user': name, 'namespace': 'traffic-mlops'}}]}


def store(name, value):
    """Write through a new file, so a running job never reads half a file."""
    run(['docker', 'run', '--rm', '-i', '--network=none', *LOCKED, '-v', ACCESS + ':' + FOLDER, IMAGE, 'sh', '-c',
         f'umask 077 && cat > {FOLDER}/{name}.new && mv {FOLDER}/{name}.new {FOLDER}/{name}'], text=json.dumps(value))


def access(args):
    admin = ['kubectl', '--kubeconfig', str(args.admin_kubeconfig.resolve(strict=True))]
    # Only the cluster entry is read; the administrator's own credentials never enter this process.
    cluster = json.loads(run([*admin, 'config', 'view', '--minify', '--flatten', '--raw',
                              '-o', 'jsonpath={.clusters[0].cluster}'], capture=True))
    token = run([*admin, '-n', 'traffic-mlops', 'create', 'token', 'traffic-delivery', '--duration=720h'],
                capture=True, timeout=60).strip()
    expires = expiry(token)
    when = datetime.fromtimestamp(expires).astimezone().strftime('%Y-%m-%d %H:%M %z')
    store('kubeconfig.json', delivery_config(cluster, token))
    store('kubeconfig.expiry.json', {'expires_unix': expires, 'expires_at': when})
    missing = []
    for verb, resource, namespaced in CHECKS:
        answer = subprocess.run(
            ['docker', 'run', '--rm', *LOCKED, '-v', ACCESS + ':' + FOLDER + ':ro', IMAGE, 'kubectl', '--kubeconfig',
             FOLDER + '/kubeconfig.json', '--request-timeout=20s', 'auth', 'can-i', verb, resource,
             *(['-n', 'traffic-mlops'] if namespaced else [])], capture_output=True, text=True, timeout=60).stdout.strip()
        print(f'can-i {verb} {resource}: {answer or "no answer"}')
        if answer != 'yes':
            missing.append(verb + ' ' + resource)
    if missing:
        raise SystemExit('The new access lacks: ' + ', '.join(missing) + '. Review deployment/rke2/delivery-rbac.yaml.')
    print('Access stored for the runner. It expires ' + when + '; run this command again before then.')


def register(args):
    token = (getpass.getpass('Registration token from GitHub: ') if sys.stdin.isatty() else sys.stdin.readline()).strip()
    if not token:
        raise SystemExit('No registration token was given.')
    run(['docker', 'run', '--rm', '-i', *LOCKED, '-v', HOME + ':/home/runner', IMAGE, 'bash', '-c',
         'read -r token && ./config.sh --unattended --url "$1" --name "$2" --labels rke2-deploy --token "$token"',
         'register', 'https://github.com/' + REPOSITORY, args.name], text=token + '\n')


def start(_):
    run(['docker', 'run', '--detach', '--name', CONTAINER, '--restart=unless-stopped', *LOCKED,
         '--env', 'TRAFFIC_REPOSITORY=' + REPOSITORY, '-v', HOME + ':/home/runner', '-v', ACCESS + ':' + FOLDER + ':ro', IMAGE])


def status(_):
    subprocess.run(['docker', 'ps', '--all', '--filter', 'name=^' + CONTAINER + '$', '--format', '{{.Names}}: {{.Status}}'])
    subprocess.run(['docker', 'run', '--rm', '--network=none', *LOCKED, '-v', ACCESS + ':' + FOLDER + ':ro', IMAGE,
                    'cat', FOLDER + '/kubeconfig.expiry.json'])
    print()


def stop(_):
    """Remove only the container: registration and access stay in their volumes."""
    run(['docker', 'stop', '--time=30', CONTAINER])
    run(['docker', 'rm', CONTAINER])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name, action in (('build', build), ('access', access), ('register', register),
                         ('start', start), ('status', status), ('stop', stop)):
        command = commands.add_parser(name)
        command.set_defaults(action=action)
        if name == 'access':
            command.add_argument('--admin-kubeconfig', required=True, type=Path)
        if name == 'register':
            command.add_argument('--name', default='rke2-linux')
    args = parser.parse_args()
    args.action(args)


if __name__ == '__main__':
    main()
