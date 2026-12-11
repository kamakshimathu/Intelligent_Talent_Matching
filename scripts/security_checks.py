"""Run local secret scans and package advisories with sanitized summaries."""

import argparse
import json
import re
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DEPENDENCY_FILES = {"ci": "requirements-ci.txt", "direct": "constraints-runtime.txt"}
FINDINGS = 1
SCAN_ERROR = 2
GITLEAKS_FINDINGS = 10
_SAFE_IDENTIFIER = re.compile(r"[A-Za-z0-9_.+!-]+")


def _run(command: list[str], *, timeout: int = 360) -> subprocess.CompletedProcess:
    # Commands are fixed scanner invocations. Only the local binary, scope,
    # and trusted inventory path are configurable by the operator.
    return subprocess.run(  # noqa: S603
        command, cwd=ROOT, capture_output=True, check=False, timeout=timeout,
    )


def _scan_error(scope: str, reason: str) -> int:
    print(f"{scope}: SCANNER ERROR ({reason}).", file=sys.stderr)
    return SCAN_ERROR


def _identifier(value: object) -> str:
    if isinstance(value, str) and _SAFE_IDENTIFIER.fullmatch(value):
        return value
    raise ValueError("invalid report identifier")


def report_dependencies(scope: str, process: subprocess.CompletedProcess) -> int:
    """Report confirmed advisory findings separately from scan failures."""
    if process.returncode not in (0, 1):
        return _scan_error(scope, "pip-audit did not complete")
    try:
        dependencies = json.loads(process.stdout)["dependencies"]
        if not dependencies or not isinstance(dependencies, list):
            raise ValueError("empty inventory")
        findings = set()
        skipped = []
        for package in dependencies:
            name = _identifier(package["name"])
            if "skip_reason" in package:
                skipped.append(name)
                continue
            version = _identifier(package["version"])
            for item in package["vulns"]:
                advisory = _identifier(item["id"])
                fixed = ", ".join(sorted({_identifier(v) for v in item["fix_versions"]})) or "not listed"
                aliases = ", ".join(sorted({_identifier(v) for v in item.get("aliases", [])})) or "none"
                findings.add(f"{name}=={version} {advisory}; aliases: {aliases}; fixed: {fixed}")
        if not skipped and bool(findings) != (process.returncode == 1):
            raise ValueError("exit status differs from advisory report")
    except (AttributeError, KeyError, TypeError, ValueError):
        return _scan_error(scope, "missing or inconsistent pip-audit report")

    print(f"{scope}: {len(dependencies) - len(skipped)} audited, {len(findings)} advisories, {len(skipped)} skipped.")
    for finding in sorted(findings):
        print(f"{scope}: {finding}")
    if skipped:
        print(f"{scope}: skipped packages: {', '.join(skipped)}")
        return _scan_error(scope, "dependency coverage is incomplete")
    return FINDINGS if findings else 0


def scan_dependencies(scopes: list[str], site_packages: Path | None) -> int:
    status = 0
    for scope in scopes:
        command = [
            sys.executable, "-m", "pip_audit", "--vulnerability-service", "pypi",
            "--strict", "--format", "json", "--desc=off", "--aliases=on", "--progress-spinner=off",
        ]
        if scope in ("runtime", "scanner"):
            inventory = Path(sysconfig.get_path("purelib")) if scope == "scanner" else site_packages
            if inventory is None or not inventory.is_dir():
                status = max(status, _scan_error(scope, "installed site-packages directory unavailable"))
                continue
            command.extend(["--path", str(inventory.resolve())])
        else:
            command.extend(["--no-deps", "--disable-pip", "-r", DEPENDENCY_FILES[scope]])
        try:
            status = max(status, report_dependencies(scope, _run(command)))
        except (OSError, subprocess.TimeoutExpired):
            status = max(status, _scan_error(scope, "pip-audit could not be started or timed out"))
    return status


def _copy_publication_tree(target: Path) -> int:
    process = _run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"])
    process.check_returncode()
    paths = set(process.stdout.decode("utf-8", errors="surrogateescape").split("\0")) - {""}
    root = ROOT.resolve()
    copied = 0
    for name in sorted(paths):
        relative = Path(name)
        if relative.anchor or ".." in relative.parts:
            raise ValueError("unexpected publication path")
        source = root / relative
        if source.is_symlink() or not source.resolve().is_relative_to(root):
            raise ValueError("unexpected linked publication path")
        if not source.exists():
            continue  # A working-tree deletion is still checked in Git history.
        if not source.is_file():
            raise ValueError("unexpected non-file publication path")
        data = source.read_bytes()
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            data = data.decode("utf-16").encode("utf-8")
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        copied += 1
    return copied


def _relative_locator(value: object, root: Path) -> str:
    if not isinstance(value, str):
        return "<location unavailable>"
    path = Path(value)
    if path.is_absolute():
        try:
            path = path.relative_to(root)
        except ValueError:
            return "<location unavailable>"
    if path.drive or ".." in path.parts:
        return "<location unavailable>"
    # Quoting also prevents control characters in Git paths from changing logs.
    return json.dumps(path.as_posix(), ensure_ascii=True)


def report_secrets(scope: str, code: int, report: Path, root: Path) -> int:
    """Print only rule, relative path, line and commit from a redacted report."""
    if code not in (0, GITLEAKS_FINDINGS):
        return _scan_error(scope, "Gitleaks did not complete")
    try:
        rows = json.loads(report.read_bytes())
        if rows is None:
            rows = []
        if not isinstance(rows, list) or bool(rows) != (code == GITLEAKS_FINDINGS):
            raise ValueError("exit status differs from findings report")
        findings = []
        for row in rows:
            rule = _identifier(row["RuleID"])
            locator = _relative_locator(row.get("File"), root)
            line = row.get("StartLine")
            line = line if type(line) is int and line > 0 else "unknown"
            commit = row.get("Commit") or ""
            if not re.fullmatch(r"[a-f0-9]{7,64}", commit):
                commit = "working tree"
            findings.append(f"{rule} at {locator}:{line} ({commit}); value redacted")
    except (OSError, KeyError, TypeError, ValueError):
        return _scan_error(scope, "missing or inconsistent Gitleaks report")
    print(f"{scope}: {len(findings)} suspected secrets.")
    for finding in findings:
        print(f"{scope}: {finding}")
    return FINDINGS if findings else 0


def scan_secrets(scanner: str) -> int:
    status = 0
    with TemporaryDirectory(prefix="talent-scan-") as directory:
        scratch = Path(directory)
        tree = scratch / "tree"
        try:
            tree.mkdir()
            count = _copy_publication_tree(tree)
            if not count:
                raise ValueError("empty publication tree")
            config = scratch / "gitleaks.toml"
            config.write_text("[extend]\nuseDefault = true\n", encoding="utf-8")
            ignores = scratch / "empty.gitleaksignore"
            ignores.touch()
        except (OSError, ValueError, subprocess.SubprocessError):
            return _scan_error("secrets", "could not prepare the local publication snapshot")
        print(f"secrets: {count} working-tree files copied to a temporary scan directory.")

        options = [
            "--no-banner", "--redact=100", "--log-level=error", "--max-decode-depth=2",
            f"--exit-code={GITLEAKS_FINDINGS}", "--report-format=json",
            f"--config={config}", f"--gitleaks-ignore-path={ignores}", "--ignore-gitleaks-allow",
        ]
        for mode, scope, flags, target in (
            ("dir", "secret worktree", [], tree),
            ("git", "secret history", ["--log-opts=--all --full-history --diff-merges=first-parent"], ROOT),
        ):
            report = scratch / f"{mode}.json"
            try:
                if mode == "git":
                    history = _run(["git", "rev-parse", "--is-shallow-repository"])
                    if history.returncode != 0 or history.stdout.strip() != b"false":
                        status = max(status, _scan_error(scope, "a full Git clone is required"))
                        continue
                result = _run([scanner, mode, *options, *flags, f"--report-path={report}", str(target)])
                status = max(status, report_secrets(scope, result.returncode, report, target))
            except (OSError, subprocess.TimeoutExpired):
                status = max(status, _scan_error(scope, "Gitleaks could not be started or timed out"))
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="check", required=True)
    dependencies = commands.add_parser("dependencies")
    dependencies.add_argument("scopes", nargs="+", choices=("runtime", "ci", "direct", "scanner"))
    dependencies.add_argument("--site-packages", type=Path)
    secrets = commands.add_parser("secrets")
    secrets.add_argument("--gitleaks", default="gitleaks")
    args = parser.parse_args()
    if args.check == "dependencies":
        return scan_dependencies(args.scopes, args.site_packages)
    return scan_secrets(args.gitleaks)


if __name__ == "__main__":
    raise SystemExit(main())
