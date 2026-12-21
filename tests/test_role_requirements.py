"""Every library a role's code imports is installed in that role's image (21/12/2026).

Each role image installs only its own requirement files (deployment/cicd/components.json),
while the test environment has every library. Prepared hours moved to Parquet on 17/12/2026
(backend/app/services/prepared_data.py imports pyarrow inside its functions), but pyarrow
was only pinned in constraints.txt, which installs nothing. Tests passed and every role
image ran without it: each dataset saved afterwards was marked "failed" to prepare
ahead. This test reads the code each role ships (roles_release.closure) and its own
requirement files, so it fails without the role images being built.
"""
import ast
from pathlib import Path
import re
import sys
import unittest

from scripts.cicd import components, roles_release

ROOT = Path(__file__).resolve().parents[1]
LOCAL_PACKAGES = {"src", "backend", "scripts", "deployment", "app", "__future__"}
# Import name -> the requirement that installs it, when the two differ.
INSTALLED_BY = {
    "sklearn": "scikit-learn",
    "botocore": "boto3",
    "starlette": "fastapi",
    "mlflow": "mlflow-skinny",
    "tensorflow": "tensorflow-cpu",
    "yaml": "pyyaml",
    "dateutil": "python-dateutil",
    "psycopg": "psycopg",
}
# Imports a role ships but never runs. The tree role carries backend/app/services/predictions.py,
# whose Keras loader (a function-level tensorflow import) only serves LSTM/GRU models;
# those are trained and replayed by the neural role.
NEVER_RUN = {("tree", "tensorflow")}


def _name(requirement: str) -> str:
    return re.sub(r"[-_.]+", "-", re.split(r"[<>=!~\[;\s]", requirement, maxsplit=1)[0]).lower()


def installed(role: str) -> set[str]:
    """Distributions the role's own requirement files install (constraints only pin versions)."""
    names = set()
    for file in components.load()["components"][role]["requirements"]:
        if file.endswith("constraints.txt"):
            continue
        path = ROOT / file if "/" in file else ROOT / "requirements" / "roles" / file
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line and not line.startswith("-"):
                names.add(_name(line))
    return names


def imported(role: str) -> dict[str, set[str]]:
    """Third-party top-level modules the role's code imports, with the files importing them.

    Imports inside ``try: ... except ImportError`` are optional and left out.
    """
    found: dict[str, set[str]] = {}
    for name, data in roles_release.closure(ROOT, role).items():
        if not name.endswith(".py"):
            continue
        tree = ast.parse(data, filename=name)
        optional = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Try) and any(
                    isinstance(handler.type, ast.Name) and handler.type.id in {"ImportError", "ModuleNotFoundError"}
                    for handler in node.handlers):
                optional.update(id(inner) for statement in node.body for inner in ast.walk(statement))
        for node in ast.walk(tree):
            if id(node) in optional:
                continue
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                top = module.split(".", 1)[0]
                if top not in sys.stdlib_module_names and top not in LOCAL_PACKAGES:
                    found.setdefault(top, set()).add(name)
    return found


class RoleRequirementTests(unittest.TestCase):
    def test_every_imported_library_is_installed_in_the_role_image(self):
        for role in roles_release.ROLES:
            with self.subTest(role=role):
                libraries = installed(role)
                missing = {
                    module: sorted(files) for module, files in imported(role).items()
                    if (role, module) not in NEVER_RUN
                    and _name(INSTALLED_BY.get(module, module)) not in libraries
                }
                self.assertEqual(missing, {}, f"{role} imports libraries its requirement files do not install")

    def test_roles_that_prepare_hours_install_pyarrow(self):
        """The case that reached production: Parquet prepared hours without pyarrow."""
        for role in roles_release.ROLES:
            if "backend/app/services/prepared_data.py" in roles_release.closure(ROOT, role):
                with self.subTest(role=role):
                    self.assertIn("pyarrow", installed(role))

    def test_the_check_sees_function_level_imports(self):
        # prepared_data imports pyarrow inside functions; a top-level-only scan would miss it.
        self.assertIn("pyarrow", imported("api"))


if __name__ == "__main__":
    unittest.main()
