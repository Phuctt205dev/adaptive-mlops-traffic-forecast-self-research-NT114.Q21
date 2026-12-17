"""The sync role image ships only modules imported at module level (roles_release.closure).

A function-level import of a project module inside a sync file is missing from the image
and crashes the artifact-sync sidecar / restore-cache init container at start (seen on
RKE2 as api-next Init:CrashLoopBackOff with ModuleNotFoundError: backend.app.core.logging_config).
"""
import ast
import importlib.util
import unittest
from pathlib import Path

from scripts.cicd import roles_release

ROOT = Path(__file__).resolve().parents[1]
PROJECT_PREFIXES = ("backend", "src", "deployment", "scripts")
# Reviewed exceptions: nested imports in functions the sync role never calls.
NOT_REACHED_BY_SYNC = {
    # delete_region() runs in the API only; the sidecar imports other names from region_cleanup.
    ("backend/app/services/region_cleanup.py", "backend.app.services.region_cleanup_resources"),
    ("backend/app/services/region_cleanup.py", "backend.app.services.region_cleanup_resources.CleanupResources"),
}


def nested_project_imports(name, data):
    """Project modules a sync file imports anywhere below module level."""
    tree = ast.parse(data, filename=name)
    top = {id(node) for node in tree.body}
    module = name[:-3].replace("/", ".")
    found = set()
    for node in ast.walk(tree):
        if id(node) in top:
            continue
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            target = node.module or ""
            if node.level:
                package = module if name.endswith("__init__.py") else module.rsplit(".", 1)[0]
                target = importlib.util.resolve_name("." * node.level + target, package)
            found.add(target)
            found.update(target + "." + alias.name for alias in node.names)
    return {item for item in found if item.split(".")[0] in PROJECT_PREFIXES}


def shipped(module, files):
    base = module.replace(".", "/")
    return base + ".py" in files or base + "/__init__.py" in files


class SyncImageClosureTests(unittest.TestCase):
    def test_every_nested_project_import_in_the_sync_image_is_shipped(self):
        files = roles_release.closure(ROOT, "sync")
        missing = {}
        for name, data in files.items():
            for module in nested_project_imports(name, data):
                if (name, module) in NOT_REACHED_BY_SYNC:
                    continue
                # "from package import name" also enqueues package.name, which may be an attribute.
                if not shipped(module, files) and not shipped(module.rsplit(".", 1)[0], files):
                    missing.setdefault(name, set()).add(module)
                elif not shipped(module, files) and (ROOT / (module.replace(".", "/") + ".py")).is_file():
                    missing.setdefault(name, set()).add(module)
        self.assertEqual(missing, {}, "Move these imports to module level or add them to the sync entrypoints")


if __name__ == "__main__":
    unittest.main()
