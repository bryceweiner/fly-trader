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


def previous(repo: str) -> tuple[int, str | None, dict]:
    """(seq, sha256 of release.json, manifest) currently on HF, or (0, None, {}) when HF has none (404). Any other
    failure stops the publish: treating an unreadable release as "none" would publish seq 1 again, which every server refuses."""
    import ssl
    cafile = os.environ.get("SSL_CERT_FILE")
    if not cafile:
        try:
            import certifi                   # python.org's Python on macOS ships without root certificates
            cafile = certifi.where()
        except ImportError:
            cafile = None
    ctx = ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()
    try:
        raw = urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/main/release.json", timeout=30, context=ctx).read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return 0, None, {}
        raise SystemExit(f"cannot read the current release from Hugging Face: HTTP {e.code}")
    except OSError as e:
        raise SystemExit(f"cannot read the current release from Hugging Face: {e}")
    man = json.loads(raw)
    return int(man["seq"]), hashlib.sha256(raw).hexdigest(), man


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
        if not src.is_file() or src.is_symlink() or rel.startswith(".git") or Path(rel).name.startswith(".git"):
            continue                                    # .git*, .github/* & co.: fly_update refuses p.startswith(".git"), and HF honours .gitignore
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
    if not a.skip_tests:
        sh(sys.executable, "-m", "pytest", "-q", "tests/test_release.py", "tests/test_autoupdate.py", "tests/test_model_io.py",
           cwd=wt, capture=False)
    if sh("git", "status", "--porcelain", cwd=wt):
        if a.dry_run:
            print("note: worktree has uncommitted changes (--dry-run does not commit them)")
        else:
            sh("git", "add", "-A", cwd=wt)
            sh("git", "commit", "-m", f"Release {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}", cwd=wt, capture=False)

    fly_update = load_fly_update(wt)
    commit = sh("git", "rev-parse", "HEAD", cwd=wt)
    seq, prev, prev_manifest = previous(a.repo)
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
        man = {"schema": 1, "seq": seq + 1, "prev_sha256": prev, "created_at": int(time.time()), "git_commit": commit,
               "code_digest": code, "fly_version": fly_version, "fly_versions": fly_versions,
               "selector_versions": selector_versions, "files": files}
        (st / "release.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
        print("signing release.json (approve the Touch ID / agent prompt)")
        sh("ssh-keygen", "-Y", "sign", "-f", str(a.key), "-n", "fly-trader-release", str(st / "release.json"))
        pub = a.key.read_text().strip() if a.key.suffix == ".pub" else sh("ssh-keygen", "-y", "-f", str(a.key))
        trusted = wt / "release" / "allowed_signers"
        material = pub.split()[1] if len(pub.split()) > 1 else pub
        if not trusted.exists() or material not in trusted.read_text():
            raise SystemExit("this key is not in the distribution's release/allowed_signers: self-hosted installs would refuse the "
                             "release. Add it there (and commit) first")
        signers = Path(d) / "allowed_signers"
        signers.write_text(f'{a.principal} namespaces="fly-trader-release" {pub}\n')
        print(sh(sys.executable, str(wt / "deploy" / "fly_update.py"), "verify", str(st), str(signers), a.principal))
        classes = sorted({f["class"] for f in files})
        print(f"release {seq + 1}: {len(files)} files ({', '.join(classes)}), commit {commit[:10]}, prev {str(prev)[:12]}")
        print(f"manifest sha256 (a new server's EXPECT_MANIFEST): {hashlib.sha256((st / 'release.json').read_bytes()).hexdigest()}")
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
