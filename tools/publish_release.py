"""Publish a signed release of the distribution to Hugging Face (manual).

    .venv/bin/python tools/publish_release.py --worktree ../fly-dist --key fly-release.pub [--branch distribution]
        [--wallet-skill-dir ~/.cache/fly-trader/wallet_skill] [--models] [--dry-run]

``--key`` is normally a PUBLIC key whose private half lives in ssh-agent (Secretive: Secure Enclave, Touch ID per
signature; later the Ledger's agent), so the signing key never exists as a file. A private key file also works.

1. Verify ``--worktree`` is on ``--branch`` (default ``distribution``) and is equal to or ahead of ``public/distribution``
   (fast-forward only; never orphan-squashes or force-pushes public history, and refuses stale branches).
2. ``--models``: run ``<worktree>/tools/make_seed.py`` into the worktree (models/ and seed/ refreshed from this Mac).
3. Run the release tests (``test_release.py``, ``test_autoupdate.py``, ``test_model_io.py``) inside the worktree, then
   commit any ``--models`` changes (skipped when nothing changed).
4. Stage EXACTLY the release files (tracked files of the worktree + the wallet-skill table named in ``TABLE``, verified
   against ``TABLE.sha256``), run the private-string leak scan, and warn on any ``infra``-class changes vs live HF.
5. Write ``release.json`` {schema, seq, prev_sha256, created_at, git_commit, code_digest, fly_version, files} and sign it
   with ``ssh-keygen -Y sign -n fly-trader-release`` (the key never leaves the Mac or its Secure Enclave).
6. Verify the staged release with the worktree's own verifier (``<worktree>/deploy/fly_update.py verify``).
7. Fast-forward push ``HEAD:refs/heads/distribution`` and signed tag ``release-<seq>`` to ``public``, then upload the
   staged directory to HF as ONE commit.

An install accepts a release only if its signature verifies against that install's ``release/allowed_signers`` and its
``seq`` is larger than the installed one (``fly_trader/ops/autoupdate.py``); ``prev_sha256`` stays chained for
manifest-chain host updaters.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

PROD_HF_REPO = "bryceweiner/fly-trader"
ARCHIVE_REL_RE = re.compile(r"^releases/(?:release-[0-9]+\.json(?:\.sig)?|allowed_signers-[0-9]+)\Z")
TABLE_NAME_RE = re.compile(r"^[a-z0-9_][a-z0-9_-]*(?:\.parquet)?\Z")
KEY_ROTATION_PRINCIPAL = "bryce-recovery"
PRIVATE_LEAK_RE = re.compile(
    "|".join(
        (
            "evo-" + "x3",
            "bryce-" + "evo",
            r"\bq" + r"sol\b",
            "E8AP" + "qcy",
            "/Us" + "ers/",
            "/ho" + "me/",
            "no-" + "push://",
            "SIGNER_" + "SOCKET",
            "VAULT_" + "ENABLED",
            "fly_trader/" + "vault",
            "vault_fly_" + "update",
            r"tail[a-z0-9-]+\.ts\.net",
        )
    ),
    re.IGNORECASE,
)
LEAK_SKIP_PREFIXES = (
    "console/src/vendor/",
    "fly_trader/ui/static/console/assets/",
    "models/",
    "seed/",
)
LEAK_SKIP_SUFFIXES = (".lock", ".png", ".ico", ".icns", ".woff2", ".bin", ".npz", ".pt", ".skops", ".parquet")
LEAK_ALLOW_TOKENS = {
    ("tests/conftest.py", "SIGNER_" + "SOCKET"),  # defensive env clear in test harness
}


# Hugging Face reads a model card's metadata from YAML at the top of README.md; GitHub would show it as a table, so it is
# added to the staged copy only (the manual uploads before signed releases prepended it by hand)
HF_CARD = """---
license: mit
pipeline_tag: reinforcement-learning
library_name: pytorch
tags:
  - solana
  - memecoin
  - pump.fun
  - robinhood-chain
  - trading
  - connectome
  - drosophila
  - flywire
---

"""


def sh(*args, cwd=None, check=True, capture=True) -> str:
    r = subprocess.run(list(args), cwd=cwd, check=check, capture_output=capture, text=True)
    return (r.stdout or "").strip()


def load_fly_update(wt: Path):
    """Load the worktree's own deploy/fly_update.py (never a different checkout's copy)."""
    mod_path = wt / "deploy" / "fly_update.py"
    if not mod_path.is_file():
        raise SystemExit(f"missing verifier: {mod_path}")
    spec = importlib.util.spec_from_file_location("fly_update_wt", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr in ("PATH_RE", "sha256_file", "classify"):
        if not hasattr(mod, attr):
            raise SystemExit(f"{mod_path} is missing {attr} (wrong fly_update.py copy?)")
    return mod


def _ssl_context():
    import ssl
    cafile = os.environ.get("SSL_CERT_FILE")
    if not cafile:
        try:
            import certifi                   # python.org's Python on macOS ships without root certificates
            cafile = certifi.where()
        except ImportError:
            cafile = None
    return ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()


def _fetch_hf_bytes(repo: str, rel_path: str, *, ctx=None, allow_404: bool = False) -> bytes | None:
    ctx = ctx or _ssl_context()
    try:
        return urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/main/{rel_path}", timeout=30, context=ctx).read()
    except urllib.error.HTTPError as e:
        if allow_404 and e.code == 404:
            return None
        raise SystemExit(f"cannot read {rel_path} from Hugging Face: HTTP {e.code}")
    except OSError as e:
        raise SystemExit(f"cannot read {rel_path} from Hugging Face: {e}")


def previous(repo: str) -> tuple[int, str | None, dict]:
    """(seq, sha256 of release.json, manifest) currently on HF, or (0, None, {}) when HF has none (404). Any other
    failure stops the publish: treating an unreadable release as "none" would publish seq 1 again, which every server refuses."""
    raw = _fetch_hf_bytes(repo, "release.json", allow_404=True)
    if raw is None:
        return 0, None, {}
    man = json.loads(raw)
    return int(man["seq"]), hashlib.sha256(raw).hexdigest(), man


def parse_release_chain(raw: bytes | str | None) -> list[dict]:
    """Parse ``release_chain.jsonl`` into a list of chain entry dicts."""
    if not raw:
        return []
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
    out: list[dict] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        item = json.loads(s)
        if isinstance(item, dict) and isinstance(item.get("seq"), int):
            out.append(item)
    return out


def fetch_existing_archive(
    repo: str,
    dest: Path,
    *,
    prev_seq: int = 0,
    list_files_fn=None,
    fetch_bytes_fn=None,
    strict: bool = True,
) -> list[dict]:
    """Fetch existing archived ``releases/release-*.json(.sig)`` and ``release_chain.jsonl`` from HF into ``dest``
    so ``upload_folder(..., delete_patterns=["*"])`` preserves the full signed release chain."""
    ctx = _ssl_context()

    def _get(rel_path: str, *, allow_404: bool = False) -> bytes | None:
        if fetch_bytes_fn is not None:
            return fetch_bytes_fn(rel_path, allow_404=allow_404)
        return _fetch_hf_bytes(repo, rel_path, ctx=ctx, allow_404=allow_404)

    chain: list[dict] = []
    try:
        if list_files_fn is not None:
            repo_files = list(list_files_fn())
        else:
            from huggingface_hub import HfApi
            repo_files = list(HfApi().list_repo_files(repo_id=repo, repo_type="model"))
    except Exception as e:
        if strict and prev_seq > 0:
            raise SystemExit(f"cannot list existing release archive on Hugging Face ({repo}): {e}") from e
        repo_files = []

    archived_paths = sorted(p for p in repo_files if ARCHIVE_REL_RE.match(p))
    for rel in archived_paths:
        data = _get(rel, allow_404=False)
        if data is not None:
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)

    try:
        raw_chain = _get("release_chain.jsonl", allow_404=True)
    except SystemExit:
        if strict and prev_seq > 0:
            raise
        raw_chain = None
    if raw_chain:
        chain = parse_release_chain(raw_chain)

    # Backfill the immediately preceding release if this repo predates releases/ archiving.
    if prev_seq > 0:
        prev_json = dest / "releases" / f"release-{prev_seq}.json"
        prev_sig = dest / "releases" / f"release-{prev_seq}.json.sig"
        prev_signers = dest / "releases" / f"allowed_signers-{prev_seq}"
        if not (prev_json.is_file() and prev_sig.is_file()):
            raw_prev = _get("release.json", allow_404=True)
            sig_prev = _get("release.json.sig", allow_404=True)
            if raw_prev is not None and sig_prev is not None:
                prev_m = json.loads(raw_prev)
                if int(prev_m.get("seq") or 0) == prev_seq:
                    prev_json.parent.mkdir(parents=True, exist_ok=True)
                    prev_json.write_bytes(raw_prev)
                    prev_sig.write_bytes(sig_prev)
                    if not prev_signers.is_file():
                        want_sha = next(
                            (f.get("sha256") for f in (prev_m.get("files") or []) if isinstance(f, dict) and f.get("path") == "release/allowed_signers"),
                            None,
                        )
                        raw_signers = _get("release/allowed_signers", allow_404=True)
                        if raw_signers is not None and (want_sha is None or hashlib.sha256(raw_signers).hexdigest() == want_sha):
                            prev_signers.write_bytes(raw_signers)
                    if not any(int(e.get("seq") or 0) == prev_seq for e in chain):
                        chain.append({
                            "seq": prev_seq,
                            "sha256": hashlib.sha256(raw_prev).hexdigest(),
                            "prev_sha256": prev_m.get("prev_sha256"),
                            "created_at": prev_m.get("created_at"),
                            "git_commit": prev_m.get("git_commit"),
                        })
    return chain


def archive_release(
    staged_dir: Path,
    manifest: dict,
    raw_manifest: bytes,
    raw_sig: bytes,
    *,
    existing_chain: list[dict] | None = None,
    signers_bytes: bytes | None = None,
    prev_signers_sha: str | None = None,
) -> dict:
    """Write ``releases/release-<seq>.json`` + ``.sig``, archive ``releases/allowed_signers-<seq>`` on initial release
    or rotation, and append/merge into ``release_chain.jsonl`` inside ``staged_dir``."""
    seq = int(manifest["seq"])
    rel_dir = staged_dir / "releases"
    rel_dir.mkdir(parents=True, exist_ok=True)
    (rel_dir / f"release-{seq}.json").write_bytes(raw_manifest)
    (rel_dir / f"release-{seq}.json.sig").write_bytes(raw_sig)
    if signers_bytes is None:
        staged_signers = staged_dir / "release" / "allowed_signers"
        if staged_signers.is_file() and not staged_signers.is_symlink():
            signers_bytes = staged_signers.read_bytes()
    cur_signers_sha = next(
        (f.get("sha256") for f in (manifest.get("files") or []) if isinstance(f, dict) and f.get("path") == "release/allowed_signers"),
        None,
    )
    if signers_bytes is not None and (prev_signers_sha is None or cur_signers_sha != prev_signers_sha):
        if cur_signers_sha is not None and hashlib.sha256(signers_bytes).hexdigest() != cur_signers_sha:
            raise SystemExit(f"staged release/allowed_signers sha256 mismatch for seq {seq}")
        (rel_dir / f"allowed_signers-{seq}").write_bytes(signers_bytes)
    entry = {
        "seq": seq,
        "sha256": hashlib.sha256(raw_manifest).hexdigest(),
        "prev_sha256": manifest.get("prev_sha256"),
        "created_at": manifest.get("created_at"),
        "git_commit": manifest.get("git_commit"),
    }
    by_seq: dict[int, dict] = {}
    for item in existing_chain or ():
        if isinstance(item, dict) and isinstance(item.get("seq"), int):
            by_seq[int(item["seq"])] = item
    by_seq[seq] = entry
    lines = [json.dumps(by_seq[k], sort_keys=True, separators=(",", ":")) for k in sorted(by_seq)]
    (staged_dir / "release_chain.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return entry


def check_min_release_file(wt: Path, *, next_seq: int, created_at: int, fly_update=None) -> tuple[int, int | None]:
    """Validate ``wt/release/min_release.json`` (if present) does not exceed the release being published."""
    fu = fly_update if fly_update is not None else load_fly_update(wt)
    min_seq, min_created_at = fu.load_min_release(wt)
    if min_seq > next_seq:
        raise SystemExit(
            f"release/min_release.json min_seq ({min_seq}) exceeds release seq being published ({next_seq})"
        )
    if min_created_at is not None and min_created_at > created_at:
        raise SystemExit(
            f"release/min_release.json min_created_at ({min_created_at}) exceeds release created_at ({created_at})"
        )
    return min_seq, min_created_at


def update_min_release_file(wt: Path, min_seq: int, min_created_at: int) -> Path:
    """Atomically write ``wt/release/min_release.json`` matching the published release floor."""
    if not isinstance(min_seq, int) or isinstance(min_seq, bool) or min_seq <= 0:
        raise SystemExit(f"invalid min_seq for min_release.json: {min_seq!r}")
    if not isinstance(min_created_at, int) or isinstance(min_created_at, bool) or min_created_at < 0:
        raise SystemExit(f"invalid min_created_at for min_release.json: {min_created_at!r}")
    dst = wt / "release" / "min_release.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"min_seq": int(min_seq), "min_created_at": int(min_created_at)}) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".min_release.", suffix=".tmp", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, dst)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return dst


def verify_staged_release(
    wt: Path,
    staged_dir: Path,
    principal: str,
    *,
    prev_allowed_signers: Path | bytes | None = None,
) -> str:
    """Verify the signed staging dir against ``wt/release/allowed_signers`` (and against ``prev_allowed_signers``
    whenever ``release/allowed_signers`` changed, proving existing installed nodes will accept the key rotation)."""
    trusted = wt / "release" / "allowed_signers"
    if not trusted.is_file():
        raise SystemExit(
            f"missing {trusted}: self-hosted installs would refuse the release. Add release/allowed_signers (and commit) first"
        )
    cur_bytes = trusted.read_bytes()
    active_lines = [l for l in cur_bytes.decode("utf-8", errors="replace").splitlines() if l.strip() and not l.lstrip().startswith("#")]
    if not active_lines:
        raise SystemExit(f"staged release failed verification against {trusted}: no active release keys")

    def _run_verify(signers_path: Path, who: str, label: str) -> str:
        r = subprocess.run(
            [sys.executable, str(wt / "deploy" / "fly_update.py"), "verify", str(staged_dir), str(signers_path), who],
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            err = (r.stderr or r.stdout or "").strip()
            raise SystemExit(
                f"staged release failed verification against {label} (principal={who!r}): {err}"
            )
        return (r.stdout or "").strip()

    if prev_allowed_signers is not None:
        prev_bytes = prev_allowed_signers.read_bytes() if isinstance(prev_allowed_signers, Path) else bytes(prev_allowed_signers)
        if prev_bytes != cur_bytes:
            if principal != KEY_ROTATION_PRINCIPAL:
                raise SystemExit(
                    f"release/allowed_signers changed vs previous release: must verify rotation with principal {KEY_ROTATION_PRINCIPAL!r}"
                )
            with tempfile.TemporaryDirectory() as td:
                prev_file = Path(td) / "prev_allowed_signers"
                prev_file.write_bytes(prev_bytes)
                return _run_verify(prev_file, principal, "previous published release/allowed_signers")
    return _run_verify(trusted, principal, str(trusted))


def assert_fast_forward(worktree: Path, remote: str = "public", remote_branch: str = "distribution") -> None:
    """Refuse to publish from a branch that is stale or diverged from public/distribution."""
    sh("git", "fetch", "-q", remote, remote_branch, cwd=worktree)
    r = subprocess.run(
        ["git", "merge-base", "--is-ancestor", f"{remote}/{remote_branch}", "HEAD"],
        cwd=worktree,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        cur = sh("git", "rev-parse", "--short", "HEAD", cwd=worktree)
        tip = sh("git", "rev-parse", "--short", f"{remote}/{remote_branch}", cwd=worktree)
        raise SystemExit(
            f"HEAD ({cur}) is NOT equal to or ahead of {remote}/{remote_branch} ({tip}). "
            "Refusing to publish from a stale or diverged branch (would revert or orphan public history)."
        )


def push_fast_forward(worktree: Path, seq: int, remote: str = "public", remote_branch: str = "distribution") -> None:
    """Fast-forward public/distribution and push signed tag release-<seq> (preserving full merge-base history)."""
    assert_fast_forward(worktree, remote=remote, remote_branch=remote_branch)
    tag = f"release-{seq}"
    sh("git", "push", remote, f"HEAD:refs/heads/{remote_branch}", cwd=worktree, capture=False)
    exists = subprocess.run(["git", "show-ref", "--verify", "--quiet", f"refs/tags/{tag}"], cwd=worktree).returncode == 0
    if not exists:
        sh("git", "tag", "-s", "-m", f"Release {seq}", tag, "HEAD", cwd=worktree, capture=False)
    sh("git", "push", remote, f"refs/tags/{tag}", cwd=worktree, capture=False)


def resolve_wallet_skill_table(worktree: Path, name: str, extra_dir: Path | None, fly_update) -> Path:
    """Locate the wallet-skill parquet named in TABLE and verify its SHA256 against TABLE.sha256."""
    if not TABLE_NAME_RE.match(name):
        raise SystemExit(f"invalid models/wallet_skill/TABLE value: {name!r}")
    sha_file = worktree / "models" / "wallet_skill" / "TABLE.sha256"
    candidates = [worktree / "models" / "wallet_skill" / name]
    if extra_dir is not None:
        candidates.append(extra_dir.expanduser().resolve() / name)
    candidates.append(Path.home() / ".cache" / "fly-trader" / "wallet_skill" / name)
    found = next((p for p in candidates if p.is_file()), None)
    if found is None:
        searched = ", ".join(str(p) for p in candidates)
        raise SystemExit(
            f"models/wallet_skill/{name} (named in TABLE) not found (searched: {searched}). "
            "Publish with --models, or pass --wallet-skill-dir."
        )
    if sha_file.is_file():
        expected = sha_file.read_text().strip().split()[0]
        actual = fly_update.sha256_file(found)
        if actual != expected:
            raise SystemExit(f"{found}: SHA256 mismatch (expected {expected}, got {actual})")
    return found


def stage(worktree: Path, dest: Path, fly_update, wallet_skill_dir: Path | None = None) -> list[dict]:
    files = [p for p in sh("git", "ls-files", "-z", cwd=worktree).split("\0") if p]
    table = worktree / "models" / "wallet_skill" / "TABLE"
    extra_sources: dict[str, Path] = {}
    if table.exists():                                  # the one table the release names (git has only its name and sha256)
        name = table.read_text().strip()
        rel_pq = f"models/wallet_skill/{name}"
        extra_sources[rel_pq] = resolve_wallet_skill_table(worktree, name, wallet_skill_dir, fly_update)
        files.append(rel_pq)
    out = []
    for rel in sorted(set(files)):
        src = extra_sources.get(rel, worktree / rel)
        if not src.is_file() or src.is_symlink() or any(seg.startswith(".git") for seg in rel.split("/")):
            continue                                    # .git*, .github/* & co.: fly_update refuses any .git* segment, and HF honours .gitignore
        if not fly_update.PATH_RE.match(rel):
            raise SystemExit(f"path not allowed in a release: {rel}")
        dst = dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if rel == "README.md" and not dst.read_text().startswith("---"):
            dst.write_text(HF_CARD + dst.read_text())
        out.append({"path": rel, "sha256": fly_update.sha256_file(dst), "size": dst.stat().st_size, "class": fly_update.classify(rel)})
    return out


def scan_leaks(staged_dir: Path, files: list[dict]) -> None:
    """Fail if any staged text file contains private hostnames, local home paths, or vault references."""
    hits: list[str] = []
    for f in files:
        rel = f["path"]
        if rel.startswith(LEAK_SKIP_PREFIXES) or rel.endswith(LEAK_SKIP_SUFFIXES):
            continue
        p = staged_dir / rel
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            m = PRIVATE_LEAK_RE.search(line)
            if m and (rel, m.group(0)) not in LEAK_ALLOW_TOKENS:
                hits.append(f"  {rel}:{lineno}: matched {m.group(0)!r}")
                if len(hits) >= 25:
                    break
        if len(hits) >= 25:
            break
    if hits:
        raise SystemExit("private-string leak scan FAILED on staged release:\n" + "\n".join(hits))


def infra_changes(prev_manifest: dict, files: list[dict]) -> list[str]:
    """Return sorted infra-class paths added, removed, or changed compared with the previous HF release."""
    prev_infra = {f["path"]: f["sha256"] for f in (prev_manifest.get("files") or []) if f.get("class") == "infra"}
    cur_infra = {f["path"]: f["sha256"] for f in files if f["class"] == "infra"}
    changed = [p for p in set(prev_infra) | set(cur_infra) if prev_infra.get(p) != cur_infra.get(p)]
    return sorted(changed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--worktree", type=Path, required=True, help="a checkout of the public distribution branch")
    ap.add_argument("--branch", default="distribution", help="expected branch name in --worktree (default: distribution)")
    ap.add_argument("--key", type=Path, required=True, help="the release key: a .pub whose private key is in ssh-agent (Secretive), or a private key file")
    ap.add_argument("--principal", default="bryce")
    ap.add_argument("--repo", default=PROD_HF_REPO)
    ap.add_argument("--wallet-skill-dir", type=Path, default=None, help="fallback directory containing the parquet named in TABLE")
    ap.add_argument("--models", action="store_true", help="refresh models/ and seed/ from this Mac first (make_seed)")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-git-push", action="store_true", help="skip pushing to public GitHub (allowed only for --dry-run or canary --repo)")
    ap.add_argument("--skip-ancestor-check", action="store_true", help="skip public/distribution ancestor check (only for --dry-run on a feature branch)")
    ap.add_argument("--dry-run", action="store_true", help="build, sign and verify, but push and upload nothing")
    a = ap.parse_args()

    if a.skip_git_push and not a.dry_run and a.repo == PROD_HF_REPO:
        raise SystemExit("--skip-git-push is refused for production HF repo (would diverge HF from GitHub distribution)")
    if a.skip_ancestor_check and not a.dry_run:
        raise SystemExit("--skip-ancestor-check is only allowed with --dry-run")

    wt = a.worktree.resolve()
    cur_branch = sh("git", "rev-parse", "--abbrev-ref", "HEAD", cwd=wt)
    if cur_branch != a.branch:
        raise SystemExit(f"the worktree must be on branch {a.branch!r} (got {cur_branch!r})")
    if not a.skip_ancestor_check:
        assert_fast_forward(wt)
    if a.models:
        sh(sys.executable, str(wt / "tools" / "make_seed.py"), "--out", str(wt), capture=False)

    fly_update = load_fly_update(wt)
    seq, prev, prev_manifest = previous(a.repo)
    next_seq = seq + 1
    prev_created = int(prev_manifest.get("created_at") or 0) if isinstance(prev_manifest, dict) else 0
    created_at = max(int(time.time()), prev_created)
    check_min_release_file(wt, next_seq=next_seq, created_at=created_at, fly_update=fly_update)
    if not a.dry_run:
        update_min_release_file(wt, next_seq, created_at)

    if not a.skip_tests:
        sh(sys.executable, "-m", "pytest", "-q", "tests/test_release.py", "tests/test_autoupdate.py", "tests/test_model_io.py",
           cwd=wt, capture=False)
    if sh("git", "status", "--porcelain", cwd=wt):
        if a.dry_run:
            print("note: worktree has uncommitted changes (--dry-run does not commit them)")
        else:
            sh("git", "add", "-A", cwd=wt)
            sh("git", "commit", "-m", f"Release {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}", cwd=wt, capture=False)

    commit = sh("git", "rev-parse", "HEAD", cwd=wt)
    with tempfile.TemporaryDirectory() as d:
        st = Path(d) / "release"
        st.mkdir()
        files = stage(wt, st, fly_update, wallet_skill_dir=a.wallet_skill_dir)
        scan_leaks(st, files)
        infra_diff = infra_changes(prev_manifest, files) if prev_manifest else []
        if infra_diff:
            print("WARNING: infra-class files changed vs live HF release (host/self-hosted updaters may require approval):")
            for p in infra_diff:
                print(f"  - {p}")
        code = hashlib.sha256("".join(f["path"] + f["sha256"] for f in files if f["class"] in ("code", "infra")).encode()).hexdigest()
        fly_version = None
        fly_versions: dict[str, dict] = {}
        selector_versions: dict[str, dict] = {}
        rs = st / "seed" / "release_seed.json"
        if rs.exists():
            for s in json.loads(rs.read_text()).get("snapshots") or []:
                note = json.loads(s["note"]) if isinstance(s.get("note"), str) else (s.get("note") or {})
                data = note.get("data")
                if not isinstance(data, dict):
                    continue
                ch = note.get("chain") or data.get("chain") or "sol"
                if s.get("kind") == "fly_selector":
                    fly_versions[ch] = data
                elif s.get("kind") == "selector":
                    selector_versions[ch] = data
            fly_version = fly_versions.get("sol") or next(iter(fly_versions.values()), None)
        prev_signers_sha = next((f.get("sha256") for f in (prev_manifest.get("files") or []) if f.get("path") == "release/allowed_signers"), None)
        cur_signers_sha = next((f.get("sha256") for f in files if f.get("path") == "release/allowed_signers"), None)
        if cur_signers_sha is None:
            raise SystemExit("staged release omits release/allowed_signers (self-hosted installs refuse releases without trusted signers)")
        prev_signers_bytes: bytes | None = None
        if prev_signers_sha is not None and cur_signers_sha != prev_signers_sha:
            if a.principal != KEY_ROTATION_PRINCIPAL:
                raise SystemExit(
                    f"release/allowed_signers changed vs previous release: must sign with --principal {KEY_ROTATION_PRINCIPAL}"
                )
            prev_signers_bytes = _fetch_hf_bytes(a.repo, "release/allowed_signers", allow_404=False)
            assert prev_signers_bytes is not None
            if hashlib.sha256(prev_signers_bytes).hexdigest() != prev_signers_sha:
                raise SystemExit("previous published release/allowed_signers sha256 mismatch on Hugging Face; refusing rotation")
        man = {"schema": 1, "seq": next_seq, "prev_sha256": prev, "created_at": created_at, "git_commit": commit,
               "code_digest": code, "fly_version": fly_version, "fly_versions": fly_versions,
               "selector_versions": selector_versions, "files": files}
        raw_manifest = (json.dumps(man, indent=1, sort_keys=True) + "\n").encode("utf-8")
        (st / "release.json").write_bytes(raw_manifest)
        print("signing release.json (approve the Touch ID / agent prompt)")
        sh("ssh-keygen", "-Y", "sign", "-f", str(a.key), "-n", "fly-trader-release", str(st / "release.json"))
        raw_sig = (st / "release.json.sig").read_bytes()
        print(verify_staged_release(wt, st, a.principal, prev_allowed_signers=prev_signers_bytes))
        existing_chain = fetch_existing_archive(a.repo, st, prev_seq=seq, strict=not a.dry_run)
        archive_release(
            st,
            man,
            raw_manifest,
            raw_sig,
            existing_chain=existing_chain,
            signers_bytes=(st / "release" / "allowed_signers").read_bytes(),
            prev_signers_sha=prev_signers_sha,
        )
        classes = sorted({f["class"] for f in files})
        print(f"release {seq + 1}: {len(files)} files ({', '.join(classes)}), commit {commit[:10]}, prev {str(prev)[:12]}")
        print(f"manifest sha256 (a new server's EXPECT_MANIFEST): {hashlib.sha256(raw_manifest).hexdigest()}")
        if a.dry_run:
            print("dry run: nothing pushed or uploaded")
            return
        if not a.skip_git_push:
            push_fast_forward(wt, seq + 1)
        from huggingface_hub import HfApi
        api = HfApi()
        api.upload_folder(folder_path=str(st), repo_id=a.repo, repo_type="model", commit_message=f"release {seq + 1} ({commit[:10]})",
                          delete_patterns=["*"])        # one commit; files no longer in the release are removed
        print(f"uploaded release {seq + 1} to https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
