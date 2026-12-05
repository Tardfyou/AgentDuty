#!/usr/bin/env python3
"""reproduce_snapshots.py - re-create and re-verify every AgentDuty-Bench v3.0 snapshot from its manifest entry.

100% portable: all paths are derived from this file's location (the directory holding manifest.json and
snapshots/) or from explicit command-line arguments. Nothing is hardcoded to a machine.

For every case in manifest.json the script
  1. clone/fetch the case's `upstream_url` into a shared blob-less partial clone (one clone per URL, cached
     under --cache-dir, default .repro_cache/ next to this script) with `--filter=blob:none --no-checkout`,
     fetching the exact 40-hex `commit`;
  2. materialize `subpaths` of that commit into <snapshots-dir>/<case_id>/ with `git archive <commit> -- <subpaths>`
     (pristine upstream bytes; node_modules/__pycache__/*.pyc are excluded);
  3. write SNAPSHOT_META.json (commit, tag, upstream_url, subpaths, target blob id + sha256);
  4. verify that `git hash-object <target_file>` equals the manifest's `target_blob_git_sha1` and that the
     file's sha256 equals `target_sha256`, and that `target_line` lies inside the file.

Usage:
  python3 reproduce_snapshots.py                      # reproduce + verify all snapshots
  python3 reproduce_snapshots.py --only ADB-D1-07 ADB-TN-11
  python3 reproduce_snapshots.py --verify-only        # only re-run step 4 against the existing snapshots/
  python3 reproduce_snapshots.py --snapshots-dir /tmp/snapshots --cache-dir /tmp/cache
  python3 reproduce_snapshots.py --manifest /path/to/manifest.json --skip-existing   # keep already-correct dirs
Requires: git >= 2.27 (partial clone + non-cone sparse patterns), python3 >= 3.8, tar.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, tarfile, tempfile, time

from pathlib import Path

HERE = Path(__file__).resolve().parent
EXCL = [":(exclude)*/node_modules/*", ":(exclude)*/__pycache__/*", ":(exclude)*/*.pyc"]
TRANSIENT = ("gnutls_handshake", "could not fetch", "remote end hung up", "RPC failed", "Could not resolve host",
             "Connection was reset", "early EOF", "Connection timed out", "Failed to connect")


def log(msg):
    print(msg, flush=True)


def git(args, cwd=None, check=True, retries=5):
    """Run git with retries on transient network failures (blob-less clones fetch on demand)."""
    last = None
    for attempt in range(retries):
        p = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
        if p.returncode == 0 or not check:
            return p
        last = p
        if not any(t in (p.stderr or "") for t in TRANSIENT) or attempt == retries - 1:
            break
        time.sleep(5)
    raise RuntimeError(f"git {' '.join(args)} failed rc={last.returncode}\n{(last.stderr or '')[-2000:]}")


def ensure_commit(url, commit, cache_dir):
    """Return the path of a partial clone of `url` (shared per URL) that has `commit` available."""
    safe = url.split("://", 1)[-1].replace("/", "__").replace(":", "_").removesuffix(".git")
    d = cache_dir / safe
    d.mkdir(parents=True, exist_ok=True)
    if not (d / ".git").exists():
        git(["init", "-q", str(d)])
        git(["-C", str(d), "remote", "add", "origin", url])
        git(["-C", str(d), "config", "extensions.partialClone", "origin"])
        git(["-C", str(d), "config", "core.repositoryformatversion", "1"])
    # is the commit already present?
    p = git(["-C", str(d), "cat-file", "-e", f"{commit}^{{commit}}"], check=False)
    if p.returncode != 0:
        log(f"  [fetch] {url} @ {commit[:12]}")
        git(["-C", str(d), "fetch", "-q", "--filter=blob:none", "--no-checkout", "origin", commit], retries=8)
    return d


def materialize(repo_dir, commit, subpaths, dest):
    """git archive <commit> -- <subpaths> into dest (blobs are fetched on demand by the partial clone)."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "snap.tar"
        for attempt in range(6):
            p = subprocess.run(["git", "-C", str(repo_dir), "archive", "--format=tar", "-o", str(tar_path), commit,
                                "--", *subpaths, *EXCL], capture_output=True, text=True)
            if p.returncode == 0 and tar_path.exists() and tar_path.stat().st_size > 0:
                with tarfile.open(tar_path) as tf:
                    tf.extractall(dest, filter="data")
                return
            if p.returncode == 0:
                raise RuntimeError(f"git archive produced no data for {repo_dir} {subpaths}")
            err = p.stderr or ""
            if not any(t in err for t in TRANSIENT) or attempt == 5:
                raise RuntimeError(f"git archive failed for {repo_dir} {subpaths}\n{err[-1500:]}")
            time.sleep(5)


def code_files(d):
    out = []
    for root, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if x not in (".git", "node_modules", "__pycache__")]
        out += [os.path.relpath(os.path.join(root, f), d) for f in files if f.endswith((".py", ".ts", ".tsx", ".js"))]
    return sorted(out)


def blob_sha1(repo_dir, commit, target_file):
    out = git(["-C", str(repo_dir), "ls-tree", commit, "--", target_file]).stdout.strip()
    return out.split("\t")[0].split()[2] if out else None


def verify(case, snap_dir, repo_dir=None):
    """Verify target bytes/line against the manifest; returns a list of problems (empty == OK)."""
    problems = []
    meta_p = snap_dir / "SNAPSHOT_META.json"
    if not meta_p.exists():
        return ["missing SNAPSHOT_META.json"]
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if meta.get("commit") != case["commit"]:
        problems.append(f"meta commit {meta.get('commit')} != {case['commit']}")
    if meta.get("upstream_url") != case["upstream_url"]:
        problems.append("meta upstream_url mismatch")
    if not code_files(snap_dir):
        problems.append("no code files")
    tf = case.get("target_file")
    if tf:
        p = snap_dir / tf
        if not p.is_file():
            problems.append(f"target_file missing: {tf}")
            return problems
        data = p.read_bytes()
        h = subprocess.run(["git", "hash-object", str(p)], capture_output=True, text=True).stdout.strip()
        if case.get("target_blob_git_sha1") and h != case["target_blob_git_sha1"]:
            problems.append(f"target blob {h} != manifest {case['target_blob_git_sha1']}")
        if case.get("target_sha256") and hashlib.sha256(data).hexdigest() != case["target_sha256"]:
            problems.append("target sha256 mismatch")
        if repo_dir is not None and blob_sha1(repo_dir, case["commit"], tf) != h:
            problems.append("target file differs from the upstream git blob at the pinned commit")
        if case.get("target_line"):
            n = data.count(b"\n") + (0 if data.endswith(b"\n") or not data else 1)
            if not 1 <= case["target_line"] <= max(n, 1):
                problems.append(f"target_line {case['target_line']} outside file ({n} lines)")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(HERE / "manifest.json"))
    ap.add_argument("--snapshots-dir", default=None, help="default: <manifest dir>/<snapshot_root>")
    ap.add_argument("--cache-dir", default=str(HERE / ".repro_cache"), help="where partial clones are cached")
    ap.add_argument("--only", nargs="*", default=None, help="reproduce only these case ids")
    ap.add_argument("--verify-only", action="store_true", help="skip cloning/materializing; verify existing snapshots")
    ap.add_argument("--skip-existing", action="store_true", help="keep snapshot dirs that already verify")
    args = ap.parse_args()

    manifest = Path(args.manifest).resolve()
    root = manifest.parent
    m = json.loads(manifest.read_text(encoding="utf-8"))
    snap_root = Path(args.snapshots_dir) if args.snapshots_dir else root / m["snapshot_root"]
    cache_dir = Path(args.cache_dir).resolve()
    cases = [c for c in m["cases"] if not args.only or c["case_id"] in set(args.only)]
    if args.only and len(cases) != len(set(args.only)):
        missing = sorted(set(args.only) - {c["case_id"] for c in cases})
        raise SystemExit(f"unknown case ids: {missing}")
    snap_root.mkdir(parents=True, exist_ok=True)
    if not args.verify_only:
        cache_dir.mkdir(parents=True, exist_ok=True)

    repo_dirs = {}
    n_ok, bad = 0, []
    t0 = time.time()
    for i, c in enumerate(cases, 1):
        cid = c["case_id"]
        dest = snap_root / cid
        repo_dir = None
        if not args.verify_only:
            url = c["upstream_url"]
            if url not in repo_dirs:
                repo_dirs[url] = ensure_commit(url, c["commit"], cache_dir)
            repo_dir = repo_dirs[url]
            if not (args.skip_existing and dest.exists() and not verify(c, dest, repo_dir)):
                materialize(repo_dir, c["commit"], c["subpaths"], dest)
                meta = {
                    "case_id": cid, "subset": c["subset"], "seam": c["seam"], "repo": c["repo"],
                    "upstream_url": url, "commit": c["commit"], "tag": c.get("tag"),
                    "version_or_commit": c["version_or_commit"], "subpaths": c["subpaths"],
                    "target_file": c.get("target_file"), "target_line": c.get("target_line"),
                    "target_blob_git_sha1": c.get("target_blob_git_sha1"), "target_sha256": c.get("target_sha256"),
                    "n_code_files": len(code_files(dest)),
                    "materialized_by": "git archive (pristine upstream bytes; no edits)",
                    "provenance_channel": c["provenance_channel"], "provenance_url": c["provenance_url"],
                    "provenance_status": c["provenance_status"],
                }
                (dest / "SNAPSHOT_META.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        problems = verify(c, dest, repo_dir)
        if problems:
            bad.append((cid, problems))
            log(f"[{i:3}/{len(cases)}] {cid:11} FAIL: {problems}")
        else:
            n_ok += 1
            log(f"[{i:3}/{len(cases)}] {cid:11} {c['subset']:11} ok  {len(code_files(dest)):4} code files  {c.get('target_file') or '-'}:{c.get('target_line') or '-'}")
    dt = time.time() - t0
    log(f"\n{n_ok}/{len(cases)} snapshots reproduced and verified ({dt:.0f}s)")
    if bad:
        for cid, probs in bad:
            log(f"  {cid}: {probs}")
        sys.exit(1)


if __name__ == "__main__":
    main()
