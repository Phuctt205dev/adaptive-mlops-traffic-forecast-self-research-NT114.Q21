"""Minimal admin dashboards. Build JSON only; never call Grafana or Kubernetes."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "deployment/observability/dashboards"
DS = {"type": "prometheus", "uid": "prometheus"}
NODES = ("mlops-node-01", "mlops-node-02", "mlops-node-03")
SERVICES = (
    ("Prediction API", "api|api-next|traffic-api", 2),
    ("Tree training", "train-tree|tree-next|traffic-training-tree", 1),
    ("Deep training", "train-neural|neural-next|traffic-training-worker", 1),
    ("Database", "postgres", 1), ("Dataset storage", "minio", 1),
    ("Model registry", "mlflow", 1), ("Airflow UI", "airflow-webserver", 1),
    ("Airflow scheduler", "airflow-scheduler", 1),
)


def fresh(selector):
    return f"({selector} and (time() - timestamp({selector}) <= 180))"


def live(selector, job):
    scraper = fresh('up{job="' + job + '"}')
    return f"({fresh(selector)} and on (instance, job) ({scraper} == 1))"


def named(expression, node=None):
    selector = 'node_uname_info{job="node-exporter"' + (f',nodename="{node}"' if node else "") + "}"
    identity = "max by (instance, job, nodename) (" + live(selector, "node-exporter") + ")"
    return "max by (nodename) ((" + expression + ") * on (instance, job) group_left(nodename) (" + identity + "))"


def resources(node=None):
    cpu = 'node_cpu_seconds_total{job="node-exporter",mode="idle"}'
    memory = 'node_memory_MemAvailable_bytes{job="node-exporter"}'
    total = 'node_memory_MemTotal_bytes{job="node-exporter"}'
    disk = 'job="node-exporter",mountpoint="/",fstype!~"tmpfs|overlay|squashfs"'
    available = "node_filesystem_avail_bytes{" + disk + "}"
    size = "node_filesystem_size_bytes{" + disk + "}"
    return {
        "Processing": named(f"100 * (1 - avg by(instance, job)(rate({cpu}[5m]) and {fresh(cpu)}))", node),
        "Memory": named("100 * (1 - " + live(memory, "node-exporter") + " / " + live(total, "node-exporter") + ")", node),
        "Storage": named("100 * (1 - " + live(available, "node-exporter") + " / " + live(size, "node-exporter") + ")", node),
        "Memory free": named(live(memory, "node-exporter"), node),
        "Storage free": named(live(available, "node-exporter"), node),
    }


def node_ready(node=None):
    selector = 'kube_node_status_condition{job="kube-state-metrics",condition="Ready",status="true"'
    selector += (f',node="{node}"' if node else "") + "}"
    return 'max by(nodename)(label_replace(max by(node)(' + live(selector, "kube-state-metrics") + '),"nodename","$1","node","(.*)"))'


def service_state(pattern, expected):
    labels = f'job="kube-state-metrics",namespace="traffic-mlops",deployment=~"{pattern}"'
    desired = "max by(deployment)(" + live("kube_deployment_spec_replicas{" + labels + "}", "kube-state-metrics") + ")"
    ready = "max by(deployment)(" + live("kube_deployment_status_replicas_ready{" + labels + "}", "kube-state-metrics") + ")"
    # Any fully ready active slot can serve this component during blue/green.
    # Missing samples remain Unknown; an intentionally stopped slot is not Ready.
    return f"((2 - max(({ready} >= bool {desired}) * ({desired} >= bool {expected}))) or vector(0))"


def inventory_status(expressions, expected):
    ready = " + ".join(f"(sum(({expression}) == bool 1))" for expression in expressions)
    present = " + ".join(f"(sum(({expression}) > bool 0))" for expression in expressions)
    return f"((2 - (({ready}) == bool {expected})) and on() (({present}) == {expected})) or vector(0)"


def resource_status(node=None):
    metrics = resources(node)
    names = ("Processing", "Memory", "Storage")
    expected = 1 if node else len(NODES)
    known = " and on() ".join(f"(count({metrics[name]}) == {expected})" for name in names)
    high = " + ".join(f"(max({metrics[name]}) >= bool 80)" for name in names)
    return f"((1 + (({high}) > bool 0)) and on() {known}) or vector(0)"


def status_mappings(attention="Needs attention"):
    return [{"type": "value", "options": {
        "0": {"text": "Unknown", "color": "gray"}, "1": {"text": "Ready", "color": "green"},
        "2": {"text": attention, "color": "orange"}, "3": {"text": "Not ready", "color": "red"}}},
        {"type": "special", "options": {"match": "null", "result": {"text": "Unknown", "color": "gray"}}}]


def thresholds(red=90):
    return {"mode": "absolute", "steps": [{"color": "green", "value": None},
        {"color": "orange", "value": 80}, {"color": "red", "value": red}]}


def target(expression, ref="A", *, legend="", trend=False, table=False):
    return {"refId": ref, "datasource": copy.deepcopy(DS), "expr": expression,
        "format": "table" if table else "time_series", "instant": not trend, "range": trend,
        "editorMode": "code", "legendFormat": legend, "exemplar": False}


def panel(identifier, title, kind, x, y, width, height, description=""):
    return {"id": identifier, "title": title, "type": kind, "description": description,
        "datasource": copy.deepcopy(DS), "gridPos": {"x": x, "y": y, "w": width, "h": height},
        "fieldConfig": {"defaults": {"noValue": "Unknown", "decimals": 0, "mappings": [
            {"type": "special", "options": {"match": "null", "result": {"text": "Unknown", "color": "gray"}}}]}, "overrides": []}}


def stat(identifier, title, expression, x, y, width, height=4, *, status=False, description=""):
    result = panel(identifier, title, "stat", x, y, width, height, description)
    result["targets"] = [target(expression)]
    result["fieldConfig"]["defaults"].update({"color": {"mode": "thresholds"}, "thresholds": thresholds()})
    if status:
        result["fieldConfig"]["defaults"]["mappings"] = status_mappings()
    result["options"] = {"colorMode": "value", "graphMode": "none", "justifyMode": "center",
        "textMode": "value", "orientation": "auto", "wideLayout": True,
        "reduceOptions": {"values": False, "calcs": ["last"], "fields": ""}, "text": {"valueSize": 28}}
    return result


API_PODS = 'kube_deployment_status_replicas_available{job="kube-state-metrics",namespace="traffic-mlops",deployment=~"api|api-next"}'
REQUESTS = 'traffic_api_requests_total{source!="probe"}'   # kubelet health checks are not user requests
DURATION = 'traffic_api_request_duration_seconds_bucket{source!="probe"}'
NGROK_DAILY = 667   # ngrok free plan: 20,000 HTTP requests per month ≈ 667 per day
# Prometheus keeps firing this because the project deliberately runs without Alertmanager (no e-mail/chat
# delivery). It is not a fault of the system, so it must not paint the Alerts tile orange; the details table
# still lists it with a plain explanation, so nothing is hidden.
QUIET_ALERTS = 'alertname!="PrometheusNotConnectedToAlertmanagers"'
# The two public pages people open; each gets its own load-time tile and line.
PAGES = (("Dashboard page", 'route="/api/v1/regions/{region_id}/forecast-dashboard"', "#338ced"),
         ("Prediction page", 'route="/api/v1/regions/{region_id}/prediction-window"', "#00a888"))
BANDS_NOTE = "An estimate from time bands, so it can read a little higher than a load-test tool (k6)."


def duration(extra=""):
    return DURATION[:-1] + ("," + extra if extra else "") + "}"


def rising(steps):
    """Thresholds where a higher value is better (red below the first step)."""
    return {"mode": "absolute", "steps": [{"color": "red", "value": None}] + [
        {"color": color, "value": value} for color, value in steps]}


def falling(orange, red):
    """Thresholds where a lower value is better."""
    return {"mode": "absolute", "steps": [{"color": "green", "value": None},
                                          {"color": "orange", "value": orange}, {"color": "red", "value": red}]}


# Series identity uses the validated categorical order (dark-surface steps). Green/orange/red stay
# reserved for status thresholds, so the three request origins use blue, aqua and violet.
ORIGINS = (("web", "Website", "#338ced"), ("cluster", "System jobs", "#00a888"), ("proxy", "Load tests", "#9887ef"))


def graph(identifier, title, x, y, width, height, description, unit):
    result = panel(identifier, title, "timeseries", x, y, width, height, description)
    result["fieldConfig"]["defaults"].update({"unit": unit, "decimals": 2, "min": 0, "color": {"mode": "fixed"},
        "custom": {"lineWidth": 2, "fillOpacity": 10, "gradientMode": "opacity", "showPoints": "never",
                   "spanNulls": False, "axisGridShow": True, "axisSoftMin": 0, "stacking": {"mode": "none", "group": "A"}}})
    result["options"] = {"legend": {"showLegend": True, "displayMode": "list", "placement": "bottom"},
                         "tooltip": {"mode": "multi", "sort": "desc"}}
    result["maxDataPoints"] = 240
    return result


def colour(name, value):
    return {"matcher": {"id": "byName", "options": name},
            "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": value}}]}


def section(identifier, title, y, collapsed=False, panels=None):
    """A row titled as the question its panels answer."""
    return {"id": identifier, "title": title, "type": "row", "collapsed": collapsed,
            "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": panels or []}


def number(identifier, title, expression, x, y, width, height, description, unit, decimals, colours, no_value="No visits"):
    """One big coloured number, no trend line: read at a glance."""
    tile = stat(identifier, title, expression, x, y, width, height, description=description)
    tile["fieldConfig"]["defaults"].update({"unit": unit, "decimals": decimals, "noValue": no_value, "thresholds": colours})
    tile["options"]["text"]["valueSize"] = 40
    return tile


def page_time(identifier, title, selector, x, y):
    tile = number(identifier, title,
        f"histogram_quantile(0.5, sum by (le) (rate({duration(selector)}[15m]))) >= 0", x, y, 6, 5,
        "Typical time to open the page, last 15 minutes: half of the visits were faster. Green under 1 s, orange from 1 s, "
        "red from 2.5 s. The slowest visits are in Details · slowest requests. " + BANDS_NOTE, "s", 1, falling(1, 2.5))
    tile["targets"][0].update(instant=False, range=True)
    tile["options"]["reduceOptions"]["calcs"] = ["lastNotNull"]
    return tile


def website(y):
    """Is the website working well? Up, fast for each page, and answering."""
    panels = [section(49, "Is the website working well?", y)]
    y += 1
    up = number(50, "Up · 7 days", f"100 * avg_over_time((sum({API_PODS}) >= bool 1)[7d:1m])", 0, y, 6, 5,
        "Share of the last 7 days when the website could be answered. Green from 99.5%.", "percent", 1,
        rising([("orange", 99), ("green", 99.5)]), "Unknown")
    panels.append(up)
    panels.append(page_time(51, "Dashboard page", PAGES[0][1], 6, y))
    panels.append(page_time(54, "Prediction page", PAGES[1][1], 12, y))
    good = number(52, "Successful · 1 h",
        f'100 * (1 - (sum(increase({REQUESTS[:-1]},status=~"5.."}}[1h])) or vector(0)) / sum(increase({REQUESTS}[1h])))',
        18, y, 6, 5, "Requests the system answered without its own error, last hour. Green from 99%, red below 95%.",
        "percent", 1, rising([("orange", 95), ("green", 99)]))
    panels.append(good)
    y += 5
    latency = graph(61, "Page load time", 0, y, 24, 7,
        "Typical time to open each page (half of the visits were faster). Dashed lines: 1 s and 2.5 s. A gap means no visits. " + BANDS_NOTE, "s")
    latency["targets"] = [target(f"histogram_quantile(0.5, sum by (le) (rate({duration(selector)}[5m])))", chr(65 + i),
                                 legend=label, trend=True) for i, (label, selector, _) in enumerate(PAGES)]
    latency["fieldConfig"]["defaults"].update(decimals=1, thresholds=falling(1, 2.5))
    latency["fieldConfig"]["defaults"]["custom"]["thresholdsStyle"] = {"mode": "dashed"}
    latency["fieldConfig"]["overrides"] = [colour(label, hue) for label, _, hue in PAGES]
    latency["options"]["tooltip"]["mode"] = "multi"
    panels.append(latency)
    return panels


def usage(y):
    """How much is it used? Requests over time by origin, the daily total, and the ngrok free quota."""
    panels = [section(72, "How much is it used?", y)]
    y += 1
    volume = graph(62, "Requests", 0, y, 12, 7,
        "Requests every 5 minutes. Website: visitors. System jobs: Airflow and training. Load tests: k6 through Tailscale.", "none")
    volume["targets"] = [target(f"sum by (source) (round(increase({REQUESTS}[5m])))", trend=True, legend="{{source}}")]
    volume["targets"][0]["interval"] = "5m"
    volume["fieldConfig"]["defaults"]["decimals"] = 0
    volume["fieldConfig"]["defaults"]["custom"].update(drawStyle="bars", fillOpacity=80, gradientMode="none", lineWidth=1,
                                                       stacking={"mode": "normal", "group": "A"})
    volume["fieldConfig"]["overrides"] = [
        {"matcher": {"id": "byName", "options": key}, "properties": [
            {"id": "displayName", "value": label}, {"id": "color", "value": {"mode": "fixed", "fixedColor": hue}}]}
        for key, label, hue in ORIGINS]
    panels.append(volume)
    total = number(64, "Requests · 24 h", f"round(sum(increase({REQUESTS}[24h])))", 12, y, 6, 7,
        "All requests answered in the last 24 hours, from every origin.", "short", 1,
        {"mode": "absolute", "steps": [{"color": "text", "value": None}]}, "0")
    total["options"]["colorMode"] = "none"
    panels.append(total)
    quota = panel(53, "ngrok quota · 24 h", "gauge", 18, y, 6, 7,
        f"Website visits in 24 hours against ngrok's free plan (20,000 a month, about {NGROK_DAILY} a day). "
        "Orange: above the daily average. Load tests do not count.")
    quota["targets"] = [target('round(sum(increase(traffic_api_requests_total{source="web"}[24h])))')]
    quota["fieldConfig"]["defaults"].update({"unit": "suffix: / " + str(NGROK_DAILY), "min": 0, "max": 2 * NGROK_DAILY, "noValue": "0",
        "color": {"mode": "thresholds"}, "thresholds": {"mode": "absolute", "steps": [
            {"color": "green", "value": None}, {"color": "orange", "value": NGROK_DAILY}]}})
    quota["options"] = {"showThresholdMarkers": True, "showThresholdLabels": False, "minVizHeight": 75, "minVizWidth": 75,
                        "sizing": "auto", "orientation": "auto", "reduceOptions": {"values": False, "calcs": ["last"], "fields": ""}}
    panels.append(quota)
    return panels


def slowest_pages(y):
    """Collapsed diagnosis: which API routes are slowest."""
    slowest = panel(63, "Slowest requests · 1 h", "bargauge", 0, y + 1, 24, 8,
        "The six slowest kinds of request in the last hour: 95 in 100 were faster than this. For finding what to speed up. " + BANDS_NOTE)
    slowest["targets"] = [target(f"topk(6, histogram_quantile(0.95, sum by (le, route) (rate({DURATION}[1h]))) >= 0)",
                                 legend="{{route}}")]
    slowest["fieldConfig"]["defaults"].update({"unit": "s", "decimals": 2, "min": 0, "color": {"mode": "thresholds"},
                                               "thresholds": falling(1, 2.5), "noValue": "No requests"})
    slowest["options"] = {"orientation": "horizontal", "displayMode": "basic", "showUnfilled": True, "valueMode": "color",
                          "namePlacement": "top", "sizing": "auto", "minVizHeight": 16,
                          "reduceOptions": {"values": False, "calcs": ["last"], "fields": ""}}
    return section(60, "Details · slowest requests", y, collapsed=True, panels=[slowest])


def document(uid, title, panels, peer_uid, peer_title):
    return {"id": None, "uid": uid, "title": title, "schemaVersion": 42, "version": 0,
        "description": "Kubernetes readiness and resource usage. Unknown means missing or stale metrics. Open panel info for definitions.",
        "editable": True, "tags": ["traffic-mlops", "rke2", "minimal"], "timezone": "browser",
        # 15 s matches the API metrics scrape; node/pod metrics arrive every 30 s (27/11: 30 s felt slow).
        "refresh": "15s", "time": {"from": "now-1h", "to": "now"},
        "timepicker": {"refresh_intervals": ["10s", "15s", "30s", "1m", "5m"]},
        "annotations": {"list": []}, "templating": {"list": []},
        "links": [{"title": peer_title, "type": "link", "url": "/d/" + peer_uid,
                   "targetBlank": False, "keepTime": True}], "panels": panels}


SERVICE_NOTES = {
    "Prediction API": "Answers the website.",
    "Tree training": "Trains Random Forest, XGBoost and LightGBM.",
    "Deep training": "Trains LSTM and GRU.",
    "Database": "PostgreSQL: data, forecasts, users.",
    "Dataset storage": "MinIO: uploaded data files.",
    "Model registry": "MLflow: trained models and scores.",
    "Airflow UI": "Web page of scheduled jobs.",
    "Airflow scheduler": "Starts the daily drift check and training runs.",
}
SHORT_NAMES = {"Dataset storage": "Data files", "Model registry": "Models", "Airflow scheduler": "Scheduler",
               "Prediction API": "API", "Tree training": "Tree training", "Deep training": "Deep training",
               "Database": "Database", "Airflow UI": "Airflow"}


def machine(expression):
    """mlops-node-01 -> Machine 1, so newcomers read a plain name."""
    return f'label_replace({expression}, "nodename", "Machine $1", "nodename", "mlops-node-0*([0-9]+)")'


def build_system():
    states = [service_state(pattern, expected) for _, pattern, expected in SERVICES]
    services = inventory_status(states, len(SERVICES))
    ready_nodes = [f"((2 - max({node_ready(node)})) or vector(0))" for node in NODES]
    nodes = inventory_status(ready_nodes, len(NODES))
    infrastructure = inventory_status([nodes, services], 2)
    ready_service_count = " + ".join(f"(({s}) == bool 1)" for s in states)
    monitor = fresh('up{job="traffic-monitoring-prometheus",container="prometheus"}')
    warnings = f'(count(ALERTS{{alertstate="firing",severity=~"warning|critical",{QUIET_ALERTS}}}) or vector(0))'
    critical = f'(count(ALERTS{{alertstate="firing",severity="critical",{QUIET_ALERTS}}}) or vector(0))'
    alert_state = f"((1 + ({warnings} > bool 0) + ({critical} > bool 0)) and on() (max({monitor}) == 1)) or vector(0)"
    panels = [section(70, "Is everything running?", 0)]
    top = (
        (1, "Overall", infrastructure, "All machines and all parts are running. Gray: no data.", None, "Needs attention"),
        (2, "Machines", f"sum({node_ready()})", "Machines that are ready, out of 3.", len(NODES), None),
        (3, "Parts", f"(({ready_service_count}) and on() (({services}) > 0))",
            "Parts of the system that are running, out of 8 (the row below).", len(SERVICES), None),
        (5, "Alerts", alert_state, "Warnings from monitoring. If not None, open Details · alerts at the bottom. "
            "Alerts are shown here only; they are not sent by e-mail.", None, "Warning"),
    )
    for index, (identifier, title, expression, note, maximum, attention) in enumerate(top):
        tile = stat(identifier, title, expression, index * 6, 1, 6, 4, status=maximum is None, description=note)
        tile["options"].update(colorMode="background", text={"valueSize": 30})
        if maximum is None:
            tile["fieldConfig"]["defaults"]["mappings"] = status_mappings(attention)
        else:
            tile["fieldConfig"]["defaults"].update({"unit": "suffix: / " + str(maximum), "thresholds": {
                "mode": "absolute", "steps": [{"color": "red", "value": None}, {"color": "green", "value": maximum}]}})
        panels.append(tile)
    alerts = panels[-1]["fieldConfig"]["defaults"]["mappings"][0]["options"]
    alerts["1"]["text"], alerts["3"]["text"] = "None", "Critical"
    for index, (name, _, _) in enumerate(SERVICES):
        service = stat(10 + index, SHORT_NAMES[name], states[index], index * 3, 5, 3, 3, status=True,
            description=SERVICE_NOTES[name] + " Red: stopped or starting.")
        service["options"]["text"]["valueSize"] = 18
        service["options"]["text"]["titleSize"] = 13
        service["fieldConfig"]["defaults"]["mappings"] = status_mappings("Not ready")
        service["fieldConfig"]["defaults"]["mappings"][0]["options"]["2"]["color"] = "red"
        panels.append(service)
    panels.append(section(71, "Are the machines busy?", 8))
    metrics = resources()
    for index, name in enumerate(("Processing", "Memory", "Storage")):
        label = {"Processing": "Processor", "Memory": "Memory", "Storage": "Disk"}[name]
        high = "95%" if index == 0 else "90%"
        # One bar per machine, busiest first: the top bar answers "which machine is busiest", the others compare.
        result = panel(20 + index, label, "bargauge", index * 8, 9, 8, 5,
            f"Share in use, busiest machine first. Orange from 80%, red from {high}. Click for details.")
        result["targets"] = [target("sort_desc(" + machine(metrics[name]) + ")", legend="{{nodename}}")]
        result["fieldConfig"]["defaults"].update({"unit": "percent", "decimals": 0, "min": 0, "max": 100,
            "color": {"mode": "thresholds"}, "thresholds": thresholds(95 if index == 0 else 90),
            "links": [{"title": "View nodes", "url": "/d/traffic-rke2-nodes"}]})
        result["options"] = {"orientation": "horizontal", "displayMode": "basic", "showUnfilled": True,
            "valueMode": "color", "namePlacement": "left", "sizing": "auto", "minVizHeight": 16,
            "reduceOptions": {"values": False, "calcs": ["last"], "fields": ""}}
        panels.append(result)
    panels.extend(website(14))
    panels.extend(usage(27))
    panels.append(slowest_pages(35))
    details = panel(31, "Alerts to check", "table", 0, 37, 24, 7,
        "Warnings raised now. 'Alerts are not e-mailed' is expected: the project shows alerts only on this dashboard.")
    details["targets"] = [target('ALERTS{alertstate="firing",severity=~"warning|critical"}', table=True)]
    details["options"] = {"showHeader": True, "cellHeight": "lg", "footer": {"show": False}}
    details["transformations"] = [{"id": "filterFieldsByName", "options": {"include": {"names": ["alertname", "severity", "namespace", "pod"]}}},
        {"id": "organize", "options": {"renameByName": {"alertname": "What to check", "severity": "Priority", "namespace": "Area", "pod": "Part"}}}]
    details["fieldConfig"]["overrides"] = [{"matcher": {"id": "byName", "options": "What to check"}, "properties": [{"id": "mappings", "value": [
        {"type": "value", "options": {"PrometheusNotConnectedToAlertmanagers": {"text": "Alerts are not e-mailed (by design)"}}}]}]}]
    panels.append(section(30, "Details · alerts", 36, collapsed=True, panels=[details]))
    result = document("traffic-system-overview", "System Overview", panels, "traffic-rke2-nodes", "Nodes")
    result["description"] = "Read from the top. Green: fine. Orange: take a look. Red: problem. Gray: no data."
    return result


def build_nodes():
    panels = []
    for index, node in enumerate(NODES):
        metrics = resources(node)
        ready = f"max({node_ready(node)})"
        resource = resource_status(node)
        state = f"(((3 - 2 * ({ready}) + (({resource}) - 1) * ({ready})) and on() (({resource}) > 0)) or (3 + 0 * (({ready}) == 0)) or vector(0))"
        role = "System" if index == 0 else "Applications"
        status = stat(1 + index * 3, f"Node {index + 1:02d} · {role}", state, index * 8, 0, 8, 4, status=True,
            description=node + ". " + ("Control plane and monitoring." if index == 0 else "Application services and training controller.") + " High use is 80% or more; it does not by itself prove an outage.")
        status["fieldConfig"]["defaults"]["mappings"] = status_mappings("High use")
        panels.append(status)
        bars = panel(2 + index * 3, f"Node {index + 1:02d} · Resources", "bargauge", index * 8, 4, 8, 7,
            "Processing: non-idle CPU, five-minute average. Memory: 1-MemAvailable/MemTotal. Storage: 1-avail/size for /. Review at 80%; high at 95% CPU or 90% memory/storage.")
        bars["targets"] = [target(metrics[name], chr(65 + i), legend=name) for i, name in enumerate(("Processing", "Memory", "Storage"))]
        bars["fieldConfig"]["defaults"].update({"unit": "percent", "min": 0, "max": 100, "color": {"mode": "thresholds"}, "thresholds": thresholds()})
        bars["fieldConfig"]["overrides"] = [{"matcher": {"id": "byName", "options": "Processing"}, "properties": [{"id": "thresholds", "value": thresholds(95)}]}]
        bars["options"] = {"orientation": "horizontal", "displayMode": "basic", "showUnfilled": True,
            "valueMode": "color", "namePlacement": "top", "sizing": "auto", "minVizHeight": 24,
            "reduceOptions": {"values": False, "calcs": ["last"], "fields": ""}}
        panels.append(bars)
        free = panel(3 + index * 3, f"Node {index + 1:02d} · Available", "stat", index * 8, 11, 8, 3,
            "Reclaimable memory available to Linux, and root filesystem space available to normal users. These are not Kubernetes scheduling reservations.")
        free["targets"] = [target(metrics[name], chr(65 + i), legend=name) for i, name in enumerate(("Memory free", "Storage free"))]
        free["fieldConfig"]["defaults"].update({"unit": "bytes", "decimals": 1, "color": {"mode": "fixed", "fixedColor": "text"}})
        free["options"] = {"colorMode": "none", "graphMode": "none", "textMode": "value_and_name", "orientation": "horizontal", "justifyMode": "center",
            "reduceOptions": {"values": False, "calcs": ["last"], "fields": ""}, "text": {"valueSize": 23, "titleSize": 13}}
        panels.append(free)
    graphs = []
    for index, name in enumerate(("Processing", "Memory", "Storage")):
        graph = panel(41 + index, name + " history", "timeseries", index * 8, 15, 8, 7,
            "One line per node. Missing samples remain gaps; the lines are not stacked.")
        graph["targets"] = [target(resources()[name], trend=True, legend="{{nodename}}")]
        graph["fieldConfig"]["defaults"].update({"unit": "percent", "min": 0, "max": 100,
            "color": {"mode": "palette-classic"}, "custom": {"lineWidth": 2, "fillOpacity": 0,
                "showPoints": "never", "spanNulls": False, "axisGridShow": False, "stacking": {"mode": "none", "group": "A"}}})
        graph["options"] = {"legend": {"showLegend": True, "displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}}
        graph["maxDataPoints"] = 180
        graphs.append(graph)
    panels.append({"id": 40, "title": "Usage history", "type": "row", "collapsed": True,
                   "gridPos": {"x": 0, "y": 14, "w": 24, "h": 1}, "panels": graphs})
    return document("traffic-rke2-nodes", "Nodes", panels, "traffic-system-overview", "System Overview")


def build():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, function in (("system-overview", build_system), ("nodes", build_nodes)):
        path = OUTPUT / (name + ".json")
        path.write_text(json.dumps(function(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    build()
