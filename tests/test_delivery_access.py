"""The reviewed delivery RBAC file must keep every permission role delivery needs.

`setup.ps1 -Action CreateAccess` re-applies deployment/rke2/delivery-rbac.yaml before
it mints a new token. On 06/11 bootstrap_roles.py added the blue/green rules to the
live Role only, so renewing the expired token would have silently removed them.
"""
from pathlib import Path
import re
import unittest

from scripts.cicd.bootstrap_roles import delivery_extra_rules

ROOT = Path(__file__).resolve().parents[1]
RBAC = ROOT / "deployment/rke2/delivery-rbac.yaml"
SETUP = ROOT / "scripts/cicd/setup.ps1"
FIELD = re.compile(r"^\s*(?:- )?(apiGroups|resources|resourceNames|verbs):\s*\[(.*)\]\s*$")


def role_rules(text):
    """Parse the flow-style rules of the delivery Role (the file's only Role)."""
    document = next(part for part in text.split("\n---") if re.search(r"^kind: Role$", part, re.M))
    rules = []
    for line in document.split("rules:", 1)[1].splitlines():
        match = FIELD.match(line)
        if not match:
            continue
        if line.lstrip().startswith("- "):
            rules.append({})
        values = [item.strip().strip("'\"") for item in match.group(2).split(",") if item.strip()]
        rules[-1][match.group(1)] = values
    return rules


def normalized(rule):
    return {key: sorted(value) for key, value in rule.items()}


class DeliveryAccessTests(unittest.TestCase):
    def test_reviewed_role_contains_every_role_delivery_rule(self):
        rules = [normalized(rule) for rule in role_rules(RBAC.read_text(encoding="utf-8"))]
        for rule in delivery_extra_rules():
            with self.subTest(rule=rule):
                self.assertIn(normalized(rule), rules)

    def test_reviewed_role_still_grants_the_original_rules(self):
        rules = [normalized(rule) for rule in role_rules(RBAC.read_text(encoding="utf-8"))]
        self.assertIn({"apiGroups": ["apps"], "resources": ["deployments"], "verbs": ["get", "list", "watch"]}, rules)
        self.assertIn({"apiGroups": [""], "resources": ["pods/exec"], "verbs": ["create", "get"]}, rules)
        self.assertNotIn("secrets", [name for rule in rules for name in rule.get("resources", [])])

    def test_create_access_checks_blue_green_permissions_and_records_expiry(self):
        text = SETUP.read_text(encoding="utf-8")
        block = text.split("$Action -eq 'CreateAccess'", 1)[1].split("elseif ($Action", 1)[0]
        checks = text.split("function Test-DeliveryAccess", 1)[1].split("\nfunction ", 1)[0]
        self.assertIn("Test-DeliveryAccess", block)
        self.assertIn("$deliveryExpiry", block)
        for permission in ("deployment/api-next", "deployment/tree-next", "deployment/neural-next",
                           "service/traffic-api", "configmaps"):
            self.assertIn(permission, checks)
        self.assertIn("kubeconfig.expiry.json", text)

    def test_private_directory_acl_can_be_set_again(self):
        # Set-Acl fails with SeSecurityPrivilege on an already-protected folder (renewal, 11/12);
        # DirectoryInfo.SetAccessControl writes only the access list and works every time.
        text = SETUP.read_text(encoding="utf-8")
        function = text.split("function New-PrivateDirectory", 1)[1].split("\nfunction ", 1)[0]
        code = "\n".join(line for line in function.splitlines() if not line.strip().startswith("#"))
        self.assertNotIn("Set-Acl", code)
        self.assertIn(".SetAccessControl($acl)", function)


if __name__ == "__main__":
    unittest.main()
