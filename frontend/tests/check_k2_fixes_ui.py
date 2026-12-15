"""Built UI with synthetic APIs only: K2 block 3 fixes (questions 1.1, 1.8 and 6.2).

- Models: "Worse than last week" tag from the saved test-hour baseline (1.1).
- Activate compares with the serving model first; a worse model asks again, a better one switches (1.8).
- Training Monitor: idle message, history kept after Dismiss, reason and what to do (6.2).
Never calls RKE2, Kaggle or GitHub. Run `npm run build` in frontend/ first.
Usage: python frontend/tests/check_k2_fixes_ui.py [SCREENSHOT_DIR]
"""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[2]
BASE = "/adaptive-mlops-traffic-forecast-self-research-NT114.Q21/"
REGION = "11111111-1111-1111-1111-111111111111"
V1, V2, V3 = ("22222222-2222-2222-2222-22222222222" + str(i) for i in (1, 2, 3))


def model(identity, version, status, *, worse=None):
    configuration = {"train_start_date": "2019-10-01", "train_end_date": "2020-01-10", "training_backend": "kaggle"}
    if worse is not None:
        configuration["naive_baseline"] = {"method": "same_hour_last_week", "lag_hours": 168, "paired_points": 239,
                                           "test_MAE": 27.7322, "model_test_MAE": 37.812,
                                           "relative_change_percent": 36.35 if worse else -20.0, "model_worse": worse}
    return {"id": identity, "region_id": REGION, "training_run_id": identity, "variant": "RandomForest",
            "version": version, "mlflow_run_id": identity, "mlflow_model_uri": "x", "artifact_uri": "x",
            "cv_mean_mae": 40.07, "cv_std_mae": 1.0, "final_test_mae": 37.81, "status": status,
            "created_at": "2026-12-15T14:41:54Z", "updated_at": "2026-12-15T14:41:54Z",
            "training_configuration": configuration, "model_comparison": []}


def comparison(candidate, version, verdict):
    worse = verdict == "worse"
    return {"status": "compared", "message": "synthetic", "candidate_model_version_id": candidate,
            "candidate_version": version, "active_model_version_id": V1, "active_version": "model_v1",
            "start_at": "2020-03-30T00:00:00+01:00", "end_at": "2020-04-05T23:00:00+01:00", "paired_points": 168,
            "candidate_mae": 50.6 if worse else 31.7, "active_mae": 40.1, "change_percent": 26.2 if worse else -20.9,
            "verdict": verdict, "candidate_vs_last_week_percent": None}


HISTORY = [
    {"training_run_id": "r1", "dataset": "TrafficVolumeData_Glasgow_GD0801_A_2019_2023.csv", "state": "completed", "backend": "kaggle", "purpose": "retrain",
     "started_at": "2026-12-15T14:37:03Z", "created_at": "2026-12-15T14:37:00Z", "model_version": "model_v2",
     "error_code": None, "error_message": None, "failure": None, "dismissed": False},
    {"training_run_id": "r2", "dataset": "hanoi.csv", "state": "failed", "backend": "kaggle", "purpose": "training",
     "started_at": "2026-12-12T14:16:55Z", "created_at": "2026-12-12T14:16:55Z", "model_version": None,
     "error_code": "training_failed", "error_message": "Training failed. The remaining work in this run was stopped.",
     "failure": {"branch": "lstm", "operation": "terminal_events", "category": "ml_execution_failed", "http_status": None,
                 "error_type": "ValueError", "source": "time_series_cross_validation.py", "line": 167}, "dismissed": True},
    {"training_run_id": "r3", "dataset": "hcm.csv", "state": "failed", "backend": "kaggle", "purpose": "training",
     "started_at": "2026-12-11T14:14:06Z", "created_at": "2026-12-11T14:14:06Z", "model_version": None,
     "error_code": "cloud_unavailable", "error_message": "Kaggle could not execute the selected job.",
     "failure": {"branch": "tree", "operation": "cleanup", "category": "connect_timeout", "http_status": None,
                 "error_type": None, "source": None, "line": None}, "dismissed": True},
    {"training_run_id": "r4", "dataset": "hcm.csv", "state": "cancelled", "backend": "local", "purpose": "training",
     "started_at": "2026-11-24T09:33:28Z", "created_at": "2026-11-24T09:33:28Z", "model_version": None,
     "error_code": "admin_cancelled", "error_message": "Cancelled by the administrator.", "failure": None, "dismissed": True},
]


def main():
    shots = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    state = {"active": V1, "activations": [], "comparisons": []}
    errors, native, cases = [], [], []

    class Handler(SimpleHTTPRequestHandler):
        def translate_path(self, path):
            return super().translate_path("/" + path[len(BASE):] if path.startswith(BASE) else path)

        def log_message(self, *args):
            pass

    def reply(route, body, status=200):
        route.fulfill(status=status, content_type="application/json", body=json.dumps(body))

    def models():
        status = lambda identity: "active" if identity == state["active"] else "candidate"
        return [model(V3, "model_v3", status(V3), worse=False), model(V2, "model_v2", status(V2), worse=True),
                model(V1, "model_v1", status(V1))]

    def respond(route):
        request, url = route.request, urlparse(route.request.url)
        path = url.path
        if "/api/v1/" not in path:
            route.continue_() if url.hostname == "127.0.0.1" else route.abort()
            return
        if request.method == "POST" and path.endswith("/activate"):
            identity = path.split("/")[-2]
            state["activations"].append(identity)
            state["active"] = identity
            reply(route, {"active_model_version": next(m for m in models() if m["id"] == identity)})
            return
        if request.method != "GET":
            reply(route, {"error": {"message": "Unexpected synthetic action"}}, 500)
            return
        if path.endswith("/comparison"):
            identity = path.split("/")[-2]
            state["comparisons"].append(identity)
            body = comparison(identity, "model_v2", "worse") if identity == V2 else comparison(identity, "model_v3", "better")
        elif path.endswith("/model-versions"):
            body = {"items": models(), "total": 3, "page": 1, "page_size": 100}
        elif path.endswith("/auth/me"):
            body = {"id": "admin", "display_name": "Admin", "email": "admin@example.test", "role": "admin", "is_active": True}
        elif path.endswith("/regions"):
            body = {"items": [{"id": REGION, "name": "Synthetic region", "timezone": "Europe/London", "latitude": 55,
                               "longitude": -4, "is_active": True, "active_model_version_id": state["active"]}]}
        elif path.endswith("/capabilities"):
            body = {"cloud_training": True, "local_training": False, "local_unavailable_reason": "x"}
        elif path.endswith("/training-monitor"):
            body = {"items": [], "enabled": True, "history": HISTORY}
        elif path.endswith("/drift-settings"):
            body = {"region_id": REGION, "auto_retrain": False}
        else:
            body = {"items": []}
        reply(route, body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(ROOT / "frontend/dist")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 1050})
            context.add_init_script("if(location.hostname==='127.0.0.1')localStorage.setItem('traffic_token','synthetic-token')")
            context.route("**/*", respond)
            page = context.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("dialog", lambda d: (native.append(d.message), d.dismiss()))
            page.goto(f"http://127.0.0.1:{server.server_port}{BASE}")

            def shot(name, locator):
                if shots is not None:
                    shots.mkdir(parents=True, exist_ok=True)
                    locator.screenshot(path=str(shots / name))

            def no_overflow(label):
                for width in (1440, 390, 320):
                    page.set_viewport_size({"width": width, "height": 900})
                    overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
                    assert overflow <= 1, f"{label}: horizontal scroll at {width}px: {overflow}"
                page.set_viewport_size({"width": 1440, "height": 1050})

            page.get_by_role("button", name="Models", exact=True).click()
            rows = page.locator(".model-management tbody tr")
            v2 = rows.filter(has_text="model_v2")
            expect(v2.locator(".last-week-warning")).to_have_text("Worse than last week")
            expect(rows.filter(has_text="model_v3").locator(".last-week-warning")).to_have_count(0)
            expect(rows.filter(has_text="model_v1").locator(".last-week-warning")).to_have_count(0)
            v2.get_by_role("button", name="Details").click()
            expect(page.locator(".model-details-row")).to_contain_text('Worse than "same hour last week" by 36.4%')
            v2.get_by_role("button", name="Hide").click()
            cases.append("1.1: tag only on the model whose saved test result loses to last week; details explain it")

            v2.get_by_role("button", name="Activate").click()
            dialog = page.get_by_role("alertdialog")
            expect(dialog).to_contain_text("model_v2 is worse than the serving model")
            expect(dialog).to_contain_text("26.2% larger")
            expect(dialog.get_by_role("button", name="Keep current model")).to_be_focused()
            shot("activate-worse-dialog.png", dialog)
            dialog.get_by_role("button", name="Keep current model").click()
            expect(dialog).to_have_count(0)
            assert state["activations"] == [], state
            cases.append("1.8: a worse model asks again; Keep current model activates nothing")

            v2.get_by_role("button", name="Activate").click()
            page.get_by_role("alertdialog").get_by_role("button", name="Activate anyway").click()
            expect(page.get_by_role("alertdialog")).to_have_count(0)
            assert state["activations"] == [V2], state
            cases.append("1.8: Activate anyway switches after the explicit confirmation")

            rows.filter(has_text="model_v3").get_by_role("button", name="Activate").click()
            expect(page.locator(".model-management .alert-success")).to_contain_text("model_v3 activated")
            assert state["activations"] == [V2, V3], state
            assert state["comparisons"] == [V2, V2, V3], state
            expect(page.get_by_role("alertdialog")).to_have_count(0)
            cases.append("1.8: a better model switches without a dialog and says how it compared")
            no_overflow("models")

            page.get_by_role("button", name="Training Monitor", exact=True).click()
            monitor = page.locator(".training-monitor")
            expect(monitor.locator(".training-monitor-idle")).to_have_text("No training is running for this region right now.")
            history = monitor.locator(".training-history tbody tr")
            expect(history).to_have_count(4)
            expect(history.nth(0)).to_contain_text("Saved model_v2")
            expect(history.nth(0)).to_contain_text("Retrain")
            expect(history.nth(1)).to_contain_text("LSTM stopped on a data check (ValueError in time_series_cross_validation.py, line 167)")
            expect(history.nth(1)).to_contain_text("choose a training window inside it")
            expect(history.nth(2)).to_contain_text("connection timed out during cleanup")
            expect(history.nth(3)).to_contain_text("Stopped by an administrator.")
            expect(history.nth(3)).not_to_contain_text("Waiting")
            shot("training-history.png", monitor)
            # Long real dataset names wrap inside their cell instead of running into "Kind".
            spill = page.evaluate("""() => [...document.querySelectorAll('.training-history-dataset')].map((cell) => {
              const range = document.createRange(); range.selectNodeContents(cell);
              return range.getBoundingClientRect().right - cell.getBoundingClientRect().right; })""")
            assert spill and max(spill) <= 1, spill
            cases.append("6.2: idle message; dismissed failures stay listed with why and what to do; long dataset names wrap")
            no_overflow("training monitor")
            browser.close()
    finally:
        server.shutdown()
    assert not errors, errors
    assert not native, native
    for case in cases:
        print("PASS", case)
    print(f"{len(cases)} cases passed")


if __name__ == "__main__":
    main()
