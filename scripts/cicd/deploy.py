"""Deliver a reviewed immutable release to the existing RKE2 application.

Plan/Verify are read-only (Plan includes server dry-runs). Apply runs only in
the approved delivery job. No training, activation, migration, pruning, base
manifest application or Secret reads are performed.
"""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.cicd.release import DIGEST_IMAGE, canonical, digest, read_json, verify
from scripts.cicd import startup
from scripts.cicd import diagnostics
from scripts.cloud_training.manage_rollout import READINESS
from scripts.shap.recover_feature_importance_cache import INVENTORY, CACHE_BYTES

ANNOTATION = "delivery.traffic/release"
COPY = "import shutil;shutil.copytree('/opt/traffic-release/{kind}','/delivery',dirs_exist_ok=True)"
GUARD_STATUS = "import json;from pathlib import Path;p=Path('/tmp/delivery-status.json');print(p.read_text() if p.exists() else json.dumps({'state':'starting'}))"
AIRFLOW_FILES = ("import hashlib,json;from pathlib import Path;"
                 "names={'dag.py':Path('/opt/airflow/dags/traffic_region_training.py'),"
                 "'airflow_control.py':Path('/opt/traffic-cloud/airflow_control.py'),"
                 "'legacy/traffic_region_training_worker.py':Path('/opt/traffic-cloud/legacy/traffic_region_training_worker.py')};"
                 "print(json.dumps({k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in names.items()}))")


def airflow_dag_check(*, compatibility=False):
    """Check the DAG selected by Airflow, including hidden auto-registration.

    Only the UI webserver may retain the reviewed preceding source. Scheduler
    execution requires exactly one candidate and controlled callables/callbacks.
    """
    parallel = {'validate_training_conf': [], 'train_tree_models': ['validate_training_conf'],
                'train_lstm': ['validate_training_conf'], 'train_gru': ['validate_training_conf'],
                'finalize_region_training': ['train_gru', 'train_lstm', 'train_tree_models']}
    profiles = [(parallel, 3)]
    if compatibility:
        serial = {**parallel, 'train_gru': ['train_lstm'],
                  'finalize_region_training': ['train_gru', 'train_tree_models']}
        profiles.append((serial, 2))
    return '''import contextlib,io,json
from airflow.models import DagBag
path='/opt/airflow/dags/traffic_region_training.py'
class CheckedDagBag(DagBag):
 def __init__(self,*args,**kwargs):
  self.candidates=[]
  super().__init__(*args,**kwargs)
 def bag_dag(self,dag,root_dag):
  if dag.dag_id=='traffic_region_training':self.candidates.append(dag)
  return super().bag_dag(dag,root_dag)
with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
 bag=CheckedDagBag(dag_folder=path,include_examples=False)
profiles=''' + repr(profiles) + '''
compatibility=''' + repr(compatibility) + '''
controlled={'validate_training_conf':'validate_cloud','train_tree_models':'tree',
            'train_lstm':'recurrent','train_gru':'recurrent','finalize_region_training':'finalize'}
legacy={'validate_training_conf':'validate_conf','train_tree_models':'execute_tree_training',
        'train_lstm':'execute_recurrent_training','train_gru':'execute_recurrent_training',
        'finalize_region_training':'finalize_training'}
def valid(dag):
 graph={name:sorted(dag.get_task(name).upstream_task_ids) for name in dag.task_ids}
 if dag.max_active_runs!=1 or not any(graph==expected and dag.max_active_tasks==limit for expected,limit in profiles):return False
 names={t.task_id:getattr(getattr(t,'python_callable',None),'__name__',None) for t in dag.tasks}
 if compatibility and names==legacy:return True
 if names!=controlled:return False
 for task in dag.tasks:
  call=task.python_callable;callback=task.on_failure_callback
  if (getattr(getattr(call,'__code__',None),'co_filename',None)!=path
      or getattr(callback,'__name__',None)!='failed'
      or getattr(getattr(callback,'__code__',None),'co_filename',None)!=path):return False
 if any(dag.get_task(task).op_kwargs.get('model_name')!=name for task,name in [('train_lstm','LSTM'),('train_gru','GRU')]):return False
 return dag.get_task('train_gru').trigger_rule=='none_failed' and dag.get_task('finalize_region_training').trigger_rule=='none_failed'
selected=bag.dags.get('traffic_region_training')
ok=(not bag.import_errors and selected is not None and bool(bag.candidates)
    and (compatibility or len(bag.candidates)==1) and all(valid(d) for d in bag.candidates))
print(json.dumps({'dag_valid':ok,'loader':'DagBag','dag_candidates':len(bag.candidates)}))
'''


DAG_CHECK = airflow_dag_check()
DAG_COMPATIBILITY_CHECK = airflow_dag_check(compatibility=True)


def now():
    return datetime.now(timezone.utc).isoformat()


def spec_hash(deployment):
    return digest(canonical(deployment["spec"]))


def ready_pods(deployment, pods):
    labels = deployment["spec"]["selector"]["matchLabels"]
    return [p for p in pods if all(p["metadata"].get("labels", {}).get(k) == v for k, v in labels.items())
            and p.get("status", {}).get("phase") == "Running" and not p["metadata"].get("deletionTimestamp")
            and p.get("status", {}).get("containerStatuses")
            and all(c.get("ready") for c in p["status"]["containerStatuses"])]


def container(deployment):
    entries = deployment["spec"]["template"]["spec"]["containers"]
    name = deployment["metadata"]["name"]
    matches = [(i, c) for i, c in enumerate(entries) if c["name"] == name or
               (not name.startswith("airflow-") and any(p.get("containerPort") == 8000 for p in c.get("ports", [])))]
    if len(matches) != 1:
        raise RuntimeError("Main container identity is ambiguous: " + name)
    return matches[0]


def release_patch(deployment, image, release_id, *, pull_secret=None, cache_sync=False):
    """Narrow patches; inverse contains references only, never raw env/specs."""
    name = deployment["metadata"]["name"]
    pod = deployment["spec"]["template"]["spec"]
    index, main = container(deployment)
    mode = "airflow" if name.startswith("airflow-") else "cloud"
    expected = ["python", "-B", "/opt/traffic-cloud/cloud_training_runtime.py"]
    if mode == "cloud" and main.get("command") != expected:
        raise RuntimeError("Entrypoint differs from the supported runtime: " + name)
    mounts = [v for v in main.get("volumeMounts", []) if v["mountPath"] == "/opt/traffic-cloud"]
    if len(mounts) != 1:
        raise RuntimeError("Expected one runtime volume: " + name)
    volume_name = mounts[0]["name"]
    volumes = pod["volumes"]
    position = next(i for i, v in enumerate(volumes) if v["name"] == volume_name)
    original = volumes[position]
    if set(original) - {"name", "configMap", "emptyDir"} or not ({"configMap", "emptyDir"} & set(original)):
        raise RuntimeError("Unsupported runtime volume type.")
    forward, inverse = [], []
    path = f"/spec/template/spec/volumes/{position}"
    forward.append({"op": "replace", "path": path, "value": {"name": volume_name, "emptyDir": {"sizeLimit": "8Mi"}}})
    inverse.insert(0, {"op": "replace", "path": path, "value": original})
    init = {"name": "delivery-source", "image": image, "imagePullPolicy": "IfNotPresent",
            "command": ["python", "-B", "-c", COPY.format(kind=mode)],
            "resources": {"requests": {"cpu": "10m", "memory": "32Mi"}, "limits": {"cpu": "250m", "memory": "128Mi"}},
            "volumeMounts": [{"name": volume_name, "mountPath": "/delivery"}]}
    old_init = pod.get("initContainers", [])
    matches = [i for i, c in enumerate(old_init) if c["name"] == "delivery-source"]
    if matches:
        if matches != [0]:
            raise RuntimeError("Delivery init container must run first.")
        path = "/spec/template/spec/initContainers/0/image"
        forward.append({"op": "replace", "path": path, "value": image})
        inverse.insert(0, {"op": "replace", "path": path, "value": old_init[0]["image"]})
    elif "initContainers" in pod:
        forward.append({"op": "add", "path": "/spec/template/spec/initContainers/0", "value": init})
        inverse.insert(0, {"op": "remove", "path": "/spec/template/spec/initContainers/0"})
    else:
        forward.append({"op": "add", "path": "/spec/template/spec/initContainers", "value": [init]})
        inverse.insert(0, {"op": "remove", "path": "/spec/template/spec/initContainers"})
    if mode == "cloud":
        path = f"/spec/template/spec/containers/{index}/image"
        forward.append({"op": "replace", "path": path, "value": image})
        inverse.insert(0, {"op": "replace", "path": path, "value": main["image"]})
    annotations = deployment["spec"]["template"]["metadata"].get("annotations")
    if annotations is None:
        forward.append({"op": "add", "path": "/spec/template/metadata/annotations", "value": {ANNOTATION: release_id}})
        inverse.insert(0, {"op": "remove", "path": "/spec/template/metadata/annotations"})
    else:
        path = "/spec/template/metadata/annotations/" + ANNOTATION.replace("/", "~1")
        forward.append({"op": "add", "path": path, "value": release_id})
        inverse.insert(0, {"op": "add", "path": path, "value": annotations[ANNOTATION]} if ANNOTATION in annotations
                       else {"op": "remove", "path": path})
    if pull_secret and not any(x["name"] == pull_secret for x in pod.get("imagePullSecrets", [])):
        if "imagePullSecrets" in pod:
            path = f"/spec/template/spec/imagePullSecrets/{len(pod['imagePullSecrets'])}"
            forward.append({"op": "add", "path": path, "value": {"name": pull_secret}})
            inverse.insert(0, {"op": "remove", "path": path})
        else:
            path = "/spec/template/spec/imagePullSecrets"
            forward.append({"op": "add", "path": path, "value": [{"name": pull_secret}]})
            inverse.insert(0, {"op": "remove", "path": path})
    if name == 'traffic-api' and cache_sync:
        matches = [(i, c) for i, c in enumerate(pod['containers']) if c['name'] == 'artifact-cache-sync']
        if len(matches) != 1:
            raise RuntimeError('Expected exactly one API cache sidecar.')
        sidecar_index, sidecar = matches[0]
        allowed = (['python', '-B', '/opt/region-cleanup/region_cleanup_entrypoint.py'],
                   ['python', '-B', '/opt/traffic-release/cache_sync.py'])
        if sidecar.get('command') not in allowed or sidecar.get('args'):
            raise RuntimeError('API cache entrypoint differs from the reviewed contract.')
        for field, value in (('image', image), ('command', allowed[1])):
            path = f'/spec/template/spec/containers/{sidecar_index}/{field}'
            forward.append({'op': 'replace', 'path': path, 'value': value})
            inverse.insert(0, {'op': 'replace', 'path': path, 'value': sidecar[field]})
        # Tune only health timing; preserve resources and the existing paths.
        path = f'/spec/template/spec/containers/{index}'
        startup_probe = {'httpGet': {'path': '/api/v1/health/live', 'port': 8000},
                         'periodSeconds': 5, 'timeoutSeconds': 3, 'failureThreshold': 36}
        for field, value in (('startupProbe', startup_probe),):
            forward.append({'op': 'add', 'path': path + '/' + field, 'value': value})
            inverse.insert(0, {'op': 'add', 'path': path + '/' + field, 'value': main[field]} if field in main
                           else {'op': 'remove', 'path': path + '/' + field})
        for field, seconds in (('readinessProbe', 5), ('livenessProbe', 3)):
            if field not in main:
                raise RuntimeError('Expected API health probes are missing.')
            probe = copy.deepcopy(main[field]); probe['timeoutSeconds'] = seconds
            forward.append({'op': 'replace', 'path': path + '/' + field, 'value': probe})
            inverse.insert(0, {'op': 'replace', 'path': path + '/' + field, 'value': main[field]})
    return forward, inverse


class ClusterOperationError(RuntimeError):
    """Public failure facts contain no command, credentials or server output."""
    def __init__(self, arguments, category, attempts, *, exit_code=None, remote_exit_code=None):
        operation = arguments[0] if arguments else ''
        resource, name = None, None
        if operation in {'get', 'patch', 'delete', 'scale'} and len(arguments) > 1:
            resource = diagnostics.identifier(arguments[1]) if not arguments[1].startswith('-') else None
            if len(arguments) > 2 and not arguments[2].startswith('-'):
                name = diagnostics.identifier(arguments[2])
        self.facts = {'operation': diagnostics.identifier(operation), 'resource': resource,
                      'name': name, 'category': category, 'attempts': attempts}
        if operation == 'rollout' and len(arguments) > 2 and '/' in arguments[2]:
            kind, _, target = arguments[2].partition('/')
            self.facts.update(resource=diagnostics.identifier(kind), name=diagnostics.identifier(target))
        if operation == 'exec':
            options = arguments[1:arguments.index('--')] if '--' in arguments else arguments[1:]
            if options and not options[0].startswith('-'):
                self.facts.update(resource='pod', name=diagnostics.identifier(options[0]))
            for index, option in enumerate(options):
                if option in {'-c', '--container'} and index + 1 < len(options):
                    self.facts['container'] = diagnostics.identifier(options[index + 1])
                    break
                if option.startswith('--container='):
                    self.facts['container'] = diagnostics.identifier(option.split('=', 1)[1])
                    break
        for key, value in (('exit_code', exit_code), ('remote_exit_code', remote_exit_code)):
            if type(value) is int and -255 <= value <= 255:
                self.facts[key] = value
        super().__init__('Cluster operation failed: ' + json.dumps(self.facts) + '; raw output omitted.')


def cluster_error_category(stderr):
    """Allowlist known transport failures; unknown/permanent errors fail fast."""
    message = (stderr or '').lower()
    for category, markers in (
        ('forbidden', ('forbidden',)),
        ('unauthorized', ('unauthorized', 'you must be logged in')),
        ('not_found', ('notfound', 'not found')),
        ('tls_verification', ('x509:', 'unknown authority', 'certificate verify failed')),
        ('remote_exit', ('command terminated with exit code', 'command terminated with signal')),
        ('timeout', ('tls handshake timeout', 'context deadline exceeded', 'i/o timeout',
                     'request timed out', 'client.timeout exceeded')),
        ('connection', ('connection reset', 'connection refused', 'unexpected eof', 'forcibly closed', 'connectex:',
                        'client connection lost', 'no route to host', 'network is unreachable', 'no such host',
                        'unable to connect to the server')),
        ('server_unavailable', ('serviceunavailable', 'service unavailable', 'gateway timeout',
                                'internalerror', 'internal server error')),
        ('throttled', ('toomanyrequests', 'too many requests')),
        ('rollout_timeout', ('timed out waiting for the condition', 'exceeded its progress deadline')),
        ('exec_transport', ('error dialing backend', 'unable to upgrade connection')),
    ):
        if any(marker in message for marker in markers):
            return category
    return 'unknown'


class Cluster:
    def __init__(self, executable, context, namespace_uid, kubeconfig):
        if not context or not namespace_uid:
            raise ValueError("An explicit context and expected namespace UID are required.")
        if not Path(kubeconfig).is_file():
            raise ValueError("An explicit delivery kubeconfig file is required.")
        self.prefix = [executable, "--kubeconfig", str(kubeconfig), "--context", context, "--request-timeout=45s", "-n", "traffic-mlops"]
        self.namespace_uid = namespace_uid

    def call(self, *arguments, value=None, timeout=100, json_output=True):
        # Replaying a write/exec could duplicate work after an ambiguous response.
        # Only ordinary GETs can retry, within the ORIGINAL total time budget.
        read = (len(arguments) > 1 and arguments[0] == 'get' and value is None
                and not arguments[1].startswith('-')
                and not any(a.split('=')[0] in {'--raw', '--watch', '--watch-only', '-w'} for a in arguments))
        deadline = time.monotonic() + timeout
        max_attempts = 3 if read else 1
        for attempt in range(1, max_attempts + 1):
            exit_code = remote_exit_code = None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ClusterOperationError(arguments, 'process_timeout', attempt - 1) from None
            try:
                result = subprocess.run([*self.prefix, *arguments], input=json.dumps(value) if value is not None else None,
                                        text=True, encoding='utf-8', capture_output=True, timeout=remaining)
            except subprocess.TimeoutExpired:
                category = 'process_timeout'
            else:
                if len(result.stdout) > 8 * 1024 * 1024:
                    raise ClusterOperationError(arguments, 'response_budget', attempt) from None
                if not result.returncode:
                    try:
                        return json.loads(result.stdout) if json_output and result.stdout.strip() else result.stdout
                    except json.JSONDecodeError:
                        raise ClusterOperationError(arguments, 'invalid_json', attempt) from None
                category = cluster_error_category(result.stderr)
                exit_code = result.returncode
                match = re.search(r'command terminated with exit code ([0-9]{1,3})(?:\D|$)', result.stderr or '')
                if match:
                    remote_exit_code = int(match[1])
            error = ClusterOperationError(arguments, category, attempt,
                                          exit_code=exit_code, remote_exit_code=remote_exit_code)
            delay = attempt  # 1s then 2s; no retry extends the caller's deadline.
            if (attempt == max_attempts or category not in
                    {'timeout', 'connection', 'server_unavailable', 'throttled', 'process_timeout'}
                    or deadline - time.monotonic() <= delay):
                raise error from None
            print(json.dumps({'cluster_read_retry': error.facts}))
            time.sleep(delay)

    def deployment(self, name):
        return self.call("get", "deployment", name, "-o", "json")

    def pod(self, deployment):
        candidates = ready_pods(deployment, self.call("get", "pods", "-o", "json")["items"])
        if not candidates:
            raise RuntimeError("A required application pod is not ready.")
        return candidates[0]["metadata"]["name"]

    def remote(self, deployment, source):
        _, main = container(deployment)
        return self.call("exec", self.pod(deployment), "-c", main["name"], "--", "python", "-B", "-c", source)

    def patch(self, deployment, operations, *, dry_run=False):
        tests = [{"op": "test", "path": "/metadata/uid", "value": deployment["metadata"]["uid"]},
                 {"op": "test", "path": "/metadata/resourceVersion", "value": deployment["metadata"]["resourceVersion"]}]
        # File avoids shell and Windows quoting of JSON; it holds only narrow
        # references/patches, never a raw Deployment or kubeconfig snapshot.
        with tempfile.TemporaryDirectory(prefix="traffic-delivery-") as directory:
            path = Path(directory) / "patch.json"
            path.write_text(json.dumps(tests + operations), encoding="utf-8")
            args = ["patch", "deployment", deployment["metadata"]["name"], "--type=json", "--patch-file=" + str(path), "-o", "json"]
            if dry_run:
                args.append("--dry-run=server")
            return self.call(*args)

    def wait(self, name):
        self.call("rollout", "status", "deployment/" + name, "--timeout=600s", "--request-timeout=650s", timeout=660, json_output=False)


class Delivery:
    def __init__(self, cluster, directory, image, journal, *, commit, pull_secret=None):
        if not DIGEST_IMAGE.fullmatch(image):
            raise ValueError("Use an image pinned by digest.")
        self.cluster, self.directory, self.image = cluster, Path(directory), image
        self.release = verify(directory, expected_commit=commit)
        self.path, self.pull_secret = Path(journal), pull_secret
        self.names = self.release["baseline"]["application_deployments"] + self.release["baseline"]["airflow_deployments"]
        if self.names != ["traffic-training-tree", "traffic-training-worker", "traffic-api", "airflow-scheduler", "airflow-webserver"]:
            raise ValueError("The release targets differ from the supported application scope.")
        self.state = read_json(self.path) if self.path.exists() else {"release_id": self.release["release_id"], "commit": commit, "image": image, "patched": []}
        if any(self.state[k] != v for k, v in (("release_id", self.release["release_id"]), ("commit", commit), ("image", image))):
            raise ValueError("Journal belongs to another immutable release.")

    def save(self, **values):
        self.state.update(values, updated_at=now())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def check_startup(self):
        proofs = []
        for name in self.release["baseline"]["application_deployments"]:
            print(json.dumps({"phase": "candidate_startup", "deployment": name}), flush=True)
            deployment = self.cluster.deployment(name)
            proof = startup.check(self.cluster, self.directory, self.release, name, deployment, container(deployment)[1])
            proofs.append(proof)
            if name == 'traffic-api' and 'sidecar_sha256' in self.release:
                pods = ready_pods(deployment, self.cluster.call('get', 'pods', '-o', 'json')['items'])
                for pod in pods:
                    proofs.append(startup.check_sidecar(self.cluster, self.directory, self.release, pod['metadata']['name']))
            self.save(startup_proofs=proofs)
        airflow = self.cluster.deployment('airflow-scheduler')
        proofs.append(startup.check_airflow(self.cluster, self.directory, self.release, airflow, container(airflow)[1]))
        self.save(startup_proofs=proofs)
        return proofs

    def inventory(self):
        namespace = self.cluster.call("get", "namespace", "traffic-mlops", "-o", "json")
        if namespace["metadata"]["uid"] != self.cluster.namespace_uid:
            raise RuntimeError("Wrong namespace/cluster identity.")
        values = {name: self.cluster.deployment(name) for name in self.names}
        api = values["traffic-api"]
        cache = next(v for v in api["spec"]["template"]["spec"]["volumes"] if v["name"] == "artifact-cache")
        if cache.get("emptyDir", {}).get("sizeLimit") != "4Gi":
            raise RuntimeError("Unexpected API cache capacity.")
        readiness = self.cluster.remote(api, READINESS)
        if readiness["active_airflow_runs"] or readiness["active_controlled_runs"] or readiness["migration_heads"] != self.release["baseline"]["migration_heads"]:
            raise RuntimeError("Training or migration state prevents delivery.")
        capacity = self.cluster.remote(api, INVENTORY)
        if capacity["restore_bytes"] > CACHE_BYTES * 4 // 5:
            raise RuntimeError("Artifact restore exceeds the API cache budget.")
        api_pods = ready_pods(api, self.cluster.call("get", "pods", "-o", "json")["items"])
        for pod in api_pods:
            data = self.cluster.call("exec", pod["metadata"]["name"], "-c", container(api)[1]["name"], "--", "python", "-B", "-c",
                                     "import os,json;s=os.statvfs('/app/models');print(json.dumps({'available':s.f_bavail*s.f_frsize}))")
            if data["available"] < CACHE_BYTES + 2 * 1024**3:
                raise RuntimeError("A serving node lacks disk headroom.")
        for name in self.names:
            deployment = values[name]
            if not ready_pods(deployment, self.cluster.call("get", "pods", "-o", "json")["items"]):
                raise RuntimeError("A required deployment is unavailable.")
            _, main = container(deployment)
            if name.startswith("airflow-") and main["image"] != self.release["baseline"]["airflow_image"]:
                raise RuntimeError("Airflow dependency image changed.")
            if not name.startswith("airflow-") and main["image"] != self.release["baseline"]["application_base_image"]:
                if not main["image"].startswith("ghcr.io/"):
                    raise RuntimeError("Application dependency image differs from the supported baseline.")
                prefix = "/api/v1/health" if name == "traffic-api" else "/health"
                source = "import json;from urllib.request import urlopen;print(json.dumps(json.load(urlopen('http://127.0.0.1:8000" + prefix + "/release',timeout=10))))"
                prior = self.cluster.remote(deployment, source)
                if prior.get("base_image") != self.release["baseline"]["application_base_image"]:
                    raise RuntimeError("Prior release dependency contract differs.")
        return values, readiness

    def plan(self):
        values, readiness = self.inventory()
        plans = {}
        for name, deployment in values.items():
            if name.startswith("airflow-") and digest(canonical(self.cluster.remote(deployment, AIRFLOW_FILES))) == self.release["airflow_sha256"]:
                plans[name] = {"uid": deployment["metadata"]["uid"], "before": spec_hash(deployment),
                               "after": spec_hash(deployment), "patch": [], "inverse": []}
                continue
            patch, inverse = release_patch(deployment, self.image, self.release["release_id"], pull_secret=self.pull_secret,
                                           cache_sync='sidecar_sha256' in self.release)
            after = self.cluster.patch(deployment, patch, dry_run=True)
            plans[name] = {"uid": deployment["metadata"]["uid"], "before": spec_hash(deployment),
                           "after": spec_hash(after), "patch": patch, "inverse": inverse}
        return values, readiness, plans

    def health(self):
        result = []
        for name in self.names:
            deployment = self.cluster.deployment(name)
            pods = ready_pods(deployment, self.cluster.call("get", "pods", "-o", "json")["items"])
            if len(pods) != deployment["spec"].get("replicas", 1):
                raise RuntimeError("Ready replica count differs: " + name)
            _, main = container(deployment)
            for pod in pods:
                if not name.startswith("airflow-") and pod["metadata"].get("annotations", {}).get(ANNOTATION) != self.release["release_id"]:
                    raise RuntimeError("A ready pod belongs to another release.")
                if name.startswith("airflow-"):
                    actual = self.cluster.call("exec", pod["metadata"]["name"], "-c", main["name"], "--", "python", "-B", "-c", AIRFLOW_FILES)
                    if digest(canonical(actual)) != self.release["airflow_sha256"]:
                        raise RuntimeError("Airflow runtime differs from the reviewed release.")
                    dag = self.cluster.call("exec", pod["metadata"]["name"], "-c", main["name"], "--", "python", "-B", "-c", DAG_CHECK)
                    if dag.get("dag_valid") is not True:
                        raise RuntimeError("Airflow DAG import/graph is invalid.")
                else:
                    prefix = "/api/v1/health" if name == "traffic-api" else "/health"
                    script = "import json;from urllib.request import urlopen;print(json.dumps(json.load(urlopen('http://127.0.0.1:8000" + prefix + "/release',timeout=10))))"
                    actual = self.cluster.call("exec", pod["metadata"]["name"], "-c", main["name"], "--", "python", "-B", "-c", script)
                    if any(actual.get(k) != self.release[v] for k, v in (("commit", "commit"), ("release_id", "release_id"), ("bundle_id", "cloud_bundle_id"))):
                        raise RuntimeError("Running application release differs.")
                    if name == "traffic-api":
                        if 'sidecar_sha256' in self.release:
                            sidecars = [c for c in pod['spec']['containers'] if c['name'] == 'artifact-cache-sync']
                            if len(sidecars) != 1 or sidecars[0]['image'] != self.image:
                                raise RuntimeError('Running sidecar image differs from the release.')
                            source = "import hashlib,json;from pathlib import Path;print(json.dumps({'sha256':hashlib.sha256(Path('/opt/traffic-release/sidecar/region_cleanup_uploader.py').read_bytes()).hexdigest()}))"
                            actual_sidecar = self.cluster.call('exec', pod['metadata']['name'], '-c', 'artifact-cache-sync', '--', 'python', '-B', '-c', source)
                            if actual_sidecar.get('sha256') != self.release['sidecar_sha256']:
                                raise RuntimeError('Running sidecar source differs from the release.')
                        script = ("import json;from urllib.request import urlopen,Request;from urllib.error import HTTPError;"
                                  "ready=json.load(urlopen('http://127.0.0.1:8000/api/v1/health/ready',timeout=20));"
                                  "print(json.dumps({'ready':ready.get('status')=='ready'}))")
                        ready = self.cluster.call("exec", pod["metadata"]["name"], "-c", main["name"], "--", "python", "-B", "-c", script)
                        if ready.get("ready") is not True:
                            raise RuntimeError("API dependencies are not ready.")
                result.append({"deployment": name, "pod": pod["metadata"]["name"], "verified": True})
        return result

    def pause(self, value):
        source = ("import requests,json;from backend.app.core.config import get_settings;s=get_settings();"
                  "r=requests.patch(s.airflow_api_url+'/dags/'+s.training_dag_id,json={'is_paused':" + repr(value) + "},"
                  "auth=(s.airflow_admin_username,s.airflow_admin_password),timeout=10);r.raise_for_status();print(json.dumps({'paused':r.json()['is_paused']}))")
        if self.cluster.remote(self.cluster.deployment("traffic-api"), source).get("paused") is not value:
            raise RuntimeError("Airflow pause state was not confirmed.")

    def guard_status(self, *, release=False):
        if release:
            self.cluster.call("exec", self.state["guard_pod"], "--", "python", "-B", "-c", "from pathlib import Path;Path('/tmp/delivery-release').touch()")
        return self.cluster.call("exec", self.state["guard_pod"], "--", "python", "-B", "-c", GUARD_STATUS)

    def guard_start_failure(self):
        details = {"phase": "startup", "error_type": "UnknownError"}
        try:
            logs = self.cluster.call("logs", self.state["guard_pod"], json_output=False)
            for line in reversed(logs.splitlines()[-20:]):
                try:
                    event = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if isinstance(event, dict) and event.get("maintenance") == "failed":
                    for key in details:
                        value = event.get(key)
                        if isinstance(value, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,59}", value):
                            details[key] = value
                    break
        except RuntimeError:
            pass
        self.save(guard_failure=details)
        return RuntimeError("Maintenance guard failed (phase=" + details["phase"] + ", type=" + details["error_type"] + ").")

    def start_guard(self, api):
        _, main = container(api)
        env = copy.deepcopy(main.get("env", []))
        # Only variable references are transferred. Reject a literal secret
        # rather than writing it to a Job or the local delivery journal.
        env = [v for v in env if "valueFrom" in v or v["name"] in {"DATABASE_URL"}]
        if any(v["name"] == "DATABASE_URL" and "value" in v for v in env):
            raise RuntimeError("Guard requires secret/config references for DATABASE_URL.")
        name = "traffic-delivery-" + self.release["release_id"][:12] + "-" + str(int(time.time()))
        pod = {"restartPolicy": "Never", "automountServiceAccountToken": False,
               "containers": [{"name": "guard", "image": self.image, "command": ["python", "-B", "/opt/traffic-release/maintenance.py"],
                               "envFrom": main.get("envFrom", []), "env": env,
                               "resources": {"requests": {"cpu": "10m", "memory": "64Mi"}, "limits": {"cpu": "250m", "memory": "256Mi"}}}]}
        if self.pull_secret:
            pod["imagePullSecrets"] = [{"name": self.pull_secret}]
        elif api["spec"]["template"]["spec"].get("imagePullSecrets"):
            pod["imagePullSecrets"] = api["spec"]["template"]["spec"]["imagePullSecrets"]
        job = {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": name, "namespace": "traffic-mlops"},
               "spec": {"backoffLimit": 0, "activeDeadlineSeconds": 3600, "ttlSecondsAfterFinished": 86400,
                        "template": {"spec": pod}}}
        self.save(guard_job=name)
        self.cluster.call("create", "-f", "-", "-o", "json", value=job)
        for _ in range(90):
            pods = self.cluster.call("get", "pods", "-l", "job-name=" + name, "-o", "json")["items"]
            if pods:
                self.save(guard_pod=pods[0]["metadata"]["name"])
            running = pods and pods[0].get("status", {}).get("phase") == "Running" and any(
                c.get("name") == "guard" and c.get("state", {}).get("running") for c in pods[0].get("status", {}).get("containerStatuses", []))
            if running:
                try:
                    status = self.guard_status()
                except RuntimeError:
                    # The container may exit after the Running snapshot. Read
                    # its terminal state/logs on the next poll, not an exec race.
                    status = {"state": "starting"}
                if status["state"] == "held":
                    self.save(guard_held=True)
                    return
                if status["state"] == "failed":
                    raise self.guard_start_failure()
            if any(p.get("status", {}).get("phase") in {"Failed", "Succeeded"} for p in pods):
                raise self.guard_start_failure()
            time.sleep(2)
        raise RuntimeError("Maintenance guard did not become ready.")

    def release_guard(self):
        self.guard_status(release=True)
        self.cluster.call("wait", "--for=condition=complete", "job/" + self.state["guard_job"], "--timeout=30s", json_output=False)
        logs = self.cluster.call("logs", self.state["guard_pod"], json_output=False)
        status = json.loads(logs.strip().splitlines()[-1])
        if status.get("maintenance") != "released" or status.get("data_unchanged") is not True:
            raise RuntimeError("Maintenance release/data continuity was not confirmed.")
        self.save(guard_held=False)

    def rollback(self):
        if self.guard_status().get("state") != "held":
            raise RuntimeError("Guard lost; automatic rollback is unsafe. Recover the recorded transaction.")
        plans = self.state["plans"]
        for name in reversed(self.state["patched"]):
            current = self.cluster.deployment(name)
            plan = plans[name]
            if current["metadata"]["uid"] == plan["uid"] and spec_hash(current) == plan["before"]:
                continue  # A timeout may have happened before the patch reached the API.
            if current["metadata"]["uid"] != plan["uid"] or spec_hash(current) != plan["after"]:
                raise RuntimeError("External deployment change prevents rollback: " + name)
            self.cluster.patch(current, plan["inverse"])
            self.cluster.wait(name)
            if spec_hash(self.cluster.deployment(name)) != plan["before"]:
                raise RuntimeError("Rollback specification differs: " + name)
        self.pause(self.state["dag_was_paused"])
        self.release_guard()
        self.save(rolled_back=True, recovery_required=False)

    def apply(self):
        if not self.image.startswith("ghcr.io/"):
            raise ValueError("Apply requires the published GHCR release image, not the Plan-only base image reference.")
        if self.state.get("started") and not (self.state.get("completed") or self.state.get("rolled_back")):
            raise RuntimeError("An interrupted delivery needs recovery; do not replay Apply.")
        self.save(preflight_only=True, started=False, completed=False, rolled_back=False,
                  guard_held=False, recovery_required=False, patched=[])
        values, readiness = self.inventory()
        if all(values[n]["spec"]["template"]["metadata"].get("annotations", {}).get(ANNOTATION) == self.release["release_id"] for n in self.release["baseline"]["application_deployments"]):
            proof = self.health()
            snapshots = {name: {'uid': value['metadata']['uid'], 'before': spec_hash(value), 'after': spec_hash(value)}
                         for name, value in values.items()}
            self.save(completed=True, up_to_date=True, proof=proof, plans=snapshots,
                      dag_was_paused=readiness['dag_paused'])
            return {"up_to_date": True}
        _, _, plans = self.plan()
        self.check_startup()
        self.save(preflight_only=False, started=True, completed=False, rolled_back=False, patched=[], plans=plans, dag_was_paused=readiness["dag_paused"])
        try:
            self.start_guard(values["traffic-api"])
            self.pause(True)
            for name in self.names:
                if self.guard_status().get("state") != "held":
                    raise RuntimeError("Maintenance guard was lost.")
                current = self.cluster.deployment(name)
                plan = plans[name]
                if current["metadata"]["uid"] != plan["uid"] or spec_hash(current) != plan["before"]:
                    raise RuntimeError("Deployment changed after review: " + name)
                if plan["before"] == plan["after"]:
                    continue
                self.save(patched=[*self.state["patched"], name])
                print(json.dumps({"phase": "rollout", "deployment": name}), flush=True)
                self.cluster.patch(current, plan["patch"])
                self.cluster.wait(name)
                if spec_hash(self.cluster.deployment(name)) != plan["after"]:
                    raise RuntimeError("Deployment differs from its validated specification.")
            proof = self.health()
            self.pause(self.state["dag_was_paused"])
            self.release_guard()
            self.save(completed=True, recovery_required=False, proof=proof)
            return {"completed": True, "commit": self.release["commit"], "release_id": self.release["release_id"]}
        except Exception:
            self.save(recovery_required=True)
            # Capture failure facts before inverse patches remove failed pods.
            # Collection is bounded and must never prevent rollback.
            try:
                evidence = diagnostics.collect(self.cluster, self.state.get('patched', []))
                target = self.path.with_suffix('.diagnostics.json')
                target.write_text(json.dumps(evidence, indent=2), encoding='utf-8')
            except Exception:
                pass
            if self.state.get("guard_held"):
                try:
                    self.rollback()
                except Exception:
                    self.save(recovery_required=True)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("Plan", "Apply", "Verify", "Rollback"))
    for name in ("directory", "image", "commit", "journal", "kubectl", "context", "namespace-uid", "kubeconfig"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--pull-secret")
    args = parser.parse_args()
    operator = Delivery(Cluster(args.kubectl, args.context, args.namespace_uid, args.kubeconfig), args.directory, args.image, args.journal,
                        commit=args.commit, pull_secret=args.pull_secret)
    try:
        if args.action == "Plan":
            _, _, plans = operator.plan()
            print(json.dumps({"server_validated_not_applied": True, "image_pull_and_startup_verified": False,
                              "changes": {n: p["before"] != p["after"] for n, p in plans.items()}}))
        elif args.action == "Apply":
            print(json.dumps(operator.apply()))
        elif args.action == "Rollback":
            operator.rollback()
            print(json.dumps({"rolled_back": True}))
        else:
            print(json.dumps({"verified": True, "pods": operator.health()}))
        return 0
    except Exception as error:
        print(json.dumps({"delivery_failed": True, "error_type": type(error).__name__, "reason": str(error) if isinstance(error, (ValueError, RuntimeError)) else "Raw details omitted.",
                          "recovery_required": operator.state.get("recovery_required", False)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
