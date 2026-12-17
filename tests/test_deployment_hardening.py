"""Static invariants of the Kubernetes, compose and image definitions.

No cluster, Docker or network access: these read the committed files only.
"""
from pathlib import Path
import json
import re
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'k8s/base'
OVERLAYS = ROOT / 'k8s/overlays'
WORKLOAD_FILES = ('postgres.yaml', 'minio.yaml', 'mlflow.yaml', 'airflow.yaml', 'traffic-api.yaml',
                  'traffic-web.yaml', 'smoke-test-job.yaml', 'backup.yaml')
# Root is allowed only for one-shot volume re-ownership steps with a minimal capability set.
ROOT_INIT = {'volume-permissions', 'prepare-artifact-dirs'}
ROOT_INIT_CAPABILITIES = {'CHOWN', 'DAC_READ_SEARCH', 'DAC_OVERRIDE'}


def documents(path):
    return [d for d in yaml.safe_load_all(path.read_text(encoding='utf-8')) if d]


def base_documents():
    return [d for name in sorted(p.name for p in BASE.glob('*.yaml')) for d in documents(BASE / name)]


def pod_spec(document):
    kind = document['kind']
    if kind in {'Deployment', 'StatefulSet', 'Job'}:
        return document['spec']['template']['spec']
    if kind == 'CronJob':
        return document['spec']['jobTemplate']['spec']['template']['spec']
    return None


def workloads():
    for name in WORKLOAD_FILES:
        for document in documents(BASE / name):
            spec = pod_spec(document)
            if spec is not None:
                yield document, spec


def containers(spec):
    return [*spec.get('initContainers', []), *spec['containers']]


def env_keys(path):
    keys = []
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line and not line.startswith('#'):
            keys.append(line.split('=', 1)[0])
    return keys


class SecretTests(unittest.TestCase):
    def test_no_secret_object_or_example_secret_is_committed_under_k8s(self):
        for path in sorted((ROOT / 'k8s').rglob('*.yaml')):
            with self.subTest(path=path.relative_to(ROOT).as_posix()):
                self.assertNotIn('secret', path.name.lower())
                self.assertNotIn('Secret', {d.get('kind') for d in documents(path)})

    def test_base_has_no_secret_and_every_full_overlay_generates_it_from_an_ignored_env_file(self):
        base = yaml.safe_load((BASE / 'kustomization.yaml').read_text(encoding='utf-8'))
        self.assertNotIn('secretGenerator', base)
        self.assertFalse([r for r in base['resources'] if 'secret' in r])
        used = {ref['secretKeyRef']['key'] for d, spec in workloads() for c in containers(spec)
                for ref in (e.get('valueFrom', {}) for e in c.get('env', [])) if 'secretKeyRef' in ref
                if ref['secretKeyRef']['name'] == 'traffic-secrets'}
        for overlay, env_file in (('local', 'secrets.env'), ('eks', 'secrets.env'), ('k3s', 'secrets.env'),
                                  ('k3s-core', '../k3s/secrets.env')):
            with self.subTest(overlay=overlay):
                value = yaml.safe_load((OVERLAYS / overlay / 'kustomization.yaml').read_text(encoding='utf-8'))
                generator, = value['secretGenerator']
                self.assertEqual(generator['name'], 'traffic-secrets')
                self.assertEqual(generator['envs'], [env_file])
                example = (OVERLAYS / overlay / env_file).parent / 'secrets.env.example'
                keys = env_keys(example)
                self.assertEqual(len(keys), len(set(keys)))
                self.assertLessEqual(used, set(keys))
                text = example.read_text(encoding='utf-8')
                for weak in ('minioadmin', 'admin123456', 'traffic_dev_password'):
                    self.assertNotIn(weak, text)
        self.assertIn('k8s/**/secrets.env', (ROOT / '.gitignore').read_text(encoding='utf-8').splitlines())

    def test_production_paths_set_app_env_production_and_local_paths_stay_development(self):
        base = documents(BASE / 'configmap.yaml')[0]
        self.assertEqual(base['data']['APP_ENV'], 'development')
        eks = documents(OVERLAYS / 'eks/patches/configmap.eks.yaml')[0]
        self.assertEqual(eks['data']['APP_ENV'], 'production')
        api = json.loads((ROOT / 'deployment/rke2/roles/api.json').read_text(encoding='utf-8'))
        main = next(c for c in api['spec']['template']['spec']['containers'] if c['name'] == 'api')
        # RKE2 reads APP_ENV from the cluster's traffic-config ConfigMap (envFrom), so production
        # mode is switched on there after the cluster secrets are rotated
        # (docs/operations/rke2-production-secrets.md); a literal here crash-looped the API
        # on a cluster still holding placeholder secrets.
        self.assertNotIn('APP_ENV', {item['name'] for item in main['env']})
        self.assertIn({'configMapRef': {'name': 'traffic-config'}}, main['envFrom'])
        compose = yaml.safe_load((ROOT / 'docker-compose.yml').read_text(encoding='utf-8'))
        self.assertEqual(compose['services']['traffic-api']['environment']['APP_ENV'], 'development')


class PodSecurityTests(unittest.TestCase):
    def test_every_base_workload_is_restricted(self):
        for document, spec in workloads():
            name = document['metadata']['name']
            pod = spec.get('securityContext', {})
            with self.subTest(workload=name):
                self.assertEqual(pod.get('seccompProfile'), {'type': 'RuntimeDefault'})
                self.assertTrue(pod.get('runAsNonRoot'))
                self.assertNotEqual(pod.get('runAsUser'), 0)
                self.assertIs(spec.get('automountServiceAccountToken'), False)
            for container in containers(spec):
                context = container.get('securityContext', {})
                with self.subTest(workload=name, container=container['name']):
                    self.assertIs(context.get('allowPrivilegeEscalation'), False)
                    self.assertNotIn('privileged', {k for k, v in context.items() if v is True})
                    self.assertEqual(context.get('capabilities', {}).get('drop'), ['ALL'])
                    resources = container.get('resources', {})
                    self.assertTrue(resources.get('requests', {}).get('memory'))
                    self.assertTrue(resources.get('limits', {}).get('memory'))
                    if context.get('runAsUser') == 0 or context.get('runAsNonRoot') is False:
                        self.assertIn(container['name'], ROOT_INIT)
                        self.assertIn(container, spec.get('initContainers', []))
                        self.assertLessEqual(set(context['capabilities'].get('add', [])), ROOT_INIT_CAPABILITIES)
                    else:
                        self.assertNotIn('add', context.get('capabilities', {}))

    def test_rke2_role_containers_cannot_escalate(self):
        for role in ('api', 'tree', 'neural'):
            value = json.loads((ROOT / 'deployment/rke2/roles' / (role + '.json')).read_text(encoding='utf-8'))
            spec = value['spec']['template']['spec']
            self.assertEqual(spec['securityContext']['seccompProfile'], {'type': 'RuntimeDefault'})
            for container in containers(spec):
                with self.subTest(role=role, container=container['name']):
                    context = container['securityContext']
                    self.assertIs(context['allowPrivilegeEscalation'], False)
                    self.assertIs(context['privileged'], False)
                    self.assertEqual(context['capabilities']['drop'], ['ALL'])
                    expected = ['DAC_OVERRIDE', 'FOWNER'] if (role, container['name']) == ('neural', 'worker') else None
                    self.assertEqual(context['capabilities'].get('add'), expected)

    def test_owned_images_do_not_run_as_root(self):
        for path in ('Dockerfile', 'infra/backend/Dockerfile', 'infra/mlflow/Dockerfile',
                     'infra/airflow/Dockerfile', 'infra/local-training/Dockerfile'):
            with self.subTest(path=path):
                users = re.findall(r'^USER (\S+)', (ROOT / path).read_text(encoding='utf-8'), re.M)
                self.assertTrue(users)
                self.assertNotIn(users[-1].split(':')[0], {'0', 'root'})
        self.assertIn('FROM nginxinc/nginx-unprivileged:', (ROOT / 'frontend/Dockerfile.prod').read_text(encoding='utf-8'))


class NetworkAndStorageTests(unittest.TestCase):
    def test_database_and_object_store_accept_only_namespace_pods(self):
        policies = {d['spec']['podSelector']['matchLabels']['app']: d for d in documents(BASE / 'network-policy.yaml')}
        self.assertEqual(set(policies), {'postgres', 'minio'})
        for app, policy in policies.items():
            with self.subTest(app=app):
                self.assertEqual(policy['spec']['policyTypes'], ['Ingress'])
                rule, = policy['spec']['ingress']
                self.assertEqual(rule['from'], [{'podSelector': {}}])

    def test_api_rollout_does_not_overlap_pods_and_migrates_once_before_start(self):
        document = next(d for d in documents(BASE / 'traffic-api.yaml') if d['kind'] == 'Deployment')
        self.assertEqual(document['spec']['strategy'], {'type': 'Recreate'})
        spec = document['spec']['template']['spec']
        migrate = next(c for c in spec['initContainers'] if c['name'] == 'migrate')
        self.assertEqual(migrate['command'], ['alembic', 'upgrade', 'head'])
        api, = spec['containers']
        self.assertNotIn('alembic', ' '.join(api['command']))
        self.assertIn('--workers', api['command'])
        self.assertEqual(api['command'][api['command'].index('--workers') + 1], '1')

    def test_airflow_scheduler_has_a_heartbeat_probe(self):
        scheduler = next(d for d in documents(BASE / 'airflow.yaml') if d['metadata']['name'] == 'airflow-scheduler')
        container, = scheduler['spec']['template']['spec']['containers']
        command = container['livenessProbe']['exec']['command']
        self.assertEqual(command[:3], ['airflow', 'jobs', 'check'])
        self.assertIn('SchedulerJob', command)

    def test_backups_dump_every_database_and_mirror_is_opt_in(self):
        jobs = {d['metadata']['name']: d for d in documents(BASE / 'backup.yaml')}
        dump = jobs['postgres-backup']
        spec = pod_spec(dump)
        variables = {e['name']: e.get('value') for c in containers(spec) for e in c.get('env', [])}
        self.assertEqual(set(variables['DATABASES'].split()), {'traffic_management', 'mlflow', 'airflow'})
        self.assertIn('BACKUP_RETENTION_DAYS', variables)
        self.assertEqual(dump['spec']['concurrencyPolicy'], 'Forbid')
        self.assertIs(jobs['minio-offsite-mirror']['spec']['suspend'], True)
        self.assertIn('backup.yaml', yaml.safe_load((BASE / 'kustomization.yaml').read_text())['resources'])
        self.assertTrue((ROOT / 'docs/operations/backup-restore.md').is_file())

    def test_only_the_stateless_web_tier_autoscales(self):
        scaling = documents(OVERLAYS / 'eks/traffic-web-scaling.yaml')
        self.assertEqual({(d['kind'], d['metadata']['name']) for d in scaling},
                         {('HorizontalPodAutoscaler', 'traffic-web'), ('PodDisruptionBudget', 'traffic-web')})
        for path in (ROOT / 'k8s').rglob('*.yaml'):
            for document in documents(path):
                if document.get('kind') == 'HorizontalPodAutoscaler':
                    self.assertEqual(document['spec']['scaleTargetRef']['name'], 'traffic-web')


class FrontendPortTests(unittest.TestCase):
    def test_frontend_container_listens_on_8080_everywhere(self):
        self.assertRegex((ROOT / 'frontend/nginx.conf').read_text(encoding='utf-8'), r'(?m)^\s*listen 8080;$')
        self.assertIn('EXPOSE 8080', (ROOT / 'frontend/Dockerfile.prod').read_text(encoding='utf-8'))
        service, deployment = documents(BASE / 'traffic-web.yaml')
        self.assertEqual(service['spec']['ports'][0]['targetPort'], 8080)
        container, = deployment['spec']['template']['spec']['containers']
        self.assertEqual(container['ports'], [{'containerPort': 8080}])
        self.assertEqual(container['readinessProbe']['httpGet']['port'], 8080)
        eks = next(d for d in documents(OVERLAYS / 'eks/patches/services-clusterip.yaml')
                   if d['metadata']['name'] == 'traffic-web')
        self.assertEqual(eks['spec']['ports'][0]['targetPort'], 8080)


class DagSourceTests(unittest.TestCase):
    def test_kubernetes_dag_copies_equal_the_canonical_airflow_dags(self):
        canonical = sorted(p.name for p in (ROOT / 'airflow/dags').glob('*.py'))
        self.assertEqual(canonical, ['traffic_region_drift_monitoring.py', 'traffic_region_training.py'])
        self.assertEqual(sorted(p.name for p in (BASE / 'airflow-dags').glob('*.py')), canonical)
        for name in canonical:
            with self.subTest(dag=name):
                self.assertEqual((BASE / 'airflow-dags' / name).read_bytes(), (ROOT / 'airflow/dags' / name).read_bytes(),
                                 'Run: cp airflow/dags/*.py k8s/base/airflow-dags/')
                self.assertNotIn('timeout=None', (ROOT / 'airflow/dags' / name).read_text(encoding='utf-8'))
        for overlay in ('base', 'overlays/k3s', 'overlays/k3s-airflow'):
            value = yaml.safe_load((ROOT / 'k8s' / overlay / 'kustomization.yaml').read_text(encoding='utf-8'))
            files = {entry.split('=', 1)[0] for entry in value['configMapGenerator'][0]['files']}
            with self.subTest(overlay=overlay):
                self.assertEqual(files, set(canonical))


class ImageTests(unittest.TestCase):
    def test_third_party_images_are_pinned(self):
        images = []
        for path in (ROOT / 'k8s').rglob('*.yaml'):
            for document in documents(path):
                spec = pod_spec(document) if isinstance(document.get('spec'), dict) else None
                images += [c['image'] for c in containers(spec) if 'image' in c] if spec and 'containers' in spec else []
        compose = yaml.safe_load((ROOT / 'docker-compose.yml').read_text(encoding='utf-8'))
        images += [s['image'] for s in compose['services'].values() if 'image' in s]
        for path in (ROOT / 'infra').rglob('Dockerfile'):
            images += re.findall(r'^FROM (\S+)', path.read_text(encoding='utf-8'), re.M)
        for path in ('Dockerfile', 'frontend/Dockerfile', 'frontend/Dockerfile.prod'):
            images += re.findall(r'^FROM (\S+)', (ROOT / path).read_text(encoding='utf-8'), re.M)
        for image in images:
            with self.subTest(image=image):
                if image.startswith('${') or image.endswith(':local'):
                    continue
                name = image.split('@')[0]
                self.assertTrue('@sha256:' in image or ':' in name.rsplit('/', 1)[-1])
                tag = name.rsplit(':', 1)[-1] if ':' in name.rsplit('/', 1)[-1] else ''
                self.assertNotIn(tag, {'latest', ''} if '@' not in image else {'latest'})
                self.assertTrue(re.search(r'\d', tag) or '@sha256:' in image, 'floating tag')

    def test_mlflow_server_matches_clients_and_migrates_before_serving(self):
        constraints = (ROOT / 'requirements/roles/constraints.txt').read_text(encoding='utf-8')
        client = re.search(r'^mlflow==(\S+)$', constraints, re.M).group(1)
        self.assertIn('mlflow==' + client, (ROOT / 'infra/mlflow/Dockerfile').read_text(encoding='utf-8'))
        start = (ROOT / 'infra/mlflow/start.sh').read_text(encoding='utf-8')
        self.assertLess(start.index('mlflow db upgrade'), start.index('exec mlflow server'))
        self.assertIn('--allowed-hosts', start)
        deployment = next(d for d in documents(BASE / 'mlflow.yaml') if d['kind'] == 'Deployment')
        container, = deployment['spec']['template']['spec']['containers']
        self.assertNotIn('command', container)
        self.assertEqual(deployment['spec']['strategy'], {'type': 'Recreate'})
        compose = yaml.safe_load((ROOT / 'docker-compose.yml').read_text(encoding='utf-8'))['services']['mlflow']
        self.assertNotIn('command', compose)

    def test_container_requirements_are_pinned_cpu_builds(self):
        self.assertEqual((ROOT / 'Dockerfile').read_bytes(), (ROOT / 'infra/backend/Dockerfile').read_bytes())
        self.assertIn('requirements/backend-cpu.txt', (ROOT / 'infra/backend/Dockerfile').read_text(encoding='utf-8'))
        lines = [l for l in (ROOT / 'requirements/backend-cpu.txt').read_text(encoding='utf-8').splitlines()
                 if l and not l.startswith('#')]
        self.assertEqual(lines[0], '-c roles/constraints.txt')
        for line in lines[1:]:
            with self.subTest(line=line):
                self.assertTrue(line.startswith('-r roles/') or '==' in line)
        self.assertNotIn('tensorflow==', ' '.join(lines))
        raw = (ROOT / 'requirements.txt').read_bytes()
        raw.decode('utf-8')
        self.assertNotIn(b'\r\n', raw)
        self.assertIn('-r requirements/backend.txt', raw.decode('utf-8'))
        ignore = (ROOT / '.dockerignore').read_text(encoding='utf-8').splitlines()
        for entry in ('.env', '.env.*', 'tests', 'frontend', '.claude', '.git'):
            self.assertIn(entry, ignore)
        self.assertIn('!docs/index.html', ignore)
        self.assertIn('node_modules', (ROOT / 'frontend/.dockerignore').read_text(encoding='utf-8').splitlines())


class WorkflowTests(unittest.TestCase):
    def test_tests_job_lints_audits_and_scans(self):
        source = (ROOT / '.github/workflows/backend-ci.yml').read_text(encoding='utf-8')
        tests = source.split('\n  tests:\n', 1)[1].split('\n  image:\n', 1)[0]
        for expected in ('ruff" check', 'pip-audit" -r requirements/roles/constraints.txt',
                         '--scanners secret --exit-code 1', 'kubectl kustomize k8s/overlays/eks'):
            self.assertIn(expected, tests)
        self.assertLess(tests.index('ruff" check'), tests.index('unittest discover'))
        for line in re.findall(r'uses: (\S+)', source):
            if not line.startswith('./'):
                self.assertRegex(line, r'@[0-9a-f]{40}$')
        for image in re.findall(r'TRIVY_IMAGE: (\S+)', source):
            self.assertRegex(image, r'@sha256:[0-9a-f]{64}$')


if __name__ == '__main__':
    unittest.main()
