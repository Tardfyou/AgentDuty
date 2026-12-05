#!/usr/bin/env python3
"""Validation for AgentDuty-Bench v3.0 (manifest.json + on-disk snapshots). 100% portable: all paths derive from
this file's location (or from the manifest path given as argv[1]); nothing is hardcoded to a machine.

Structural assertions
  * benchmark name is v3.0; 160 <= total_cases == len(cases) <= 180 (expected: 170)
  * composition: ADVi 76 (D1 16 / D2 18 / D3 20 / D4 22), TN_PATCHED 32, TN_HARDENED 42, P2Xi_DATA 20
  * case_ids unique, clean and sequential (ADB-D1-01..16, ADB-D2-01..18, ADB-D3-01..20, ADB-D4-01..22,
    ADB-TN-01..74, ADB-P2X-01..20); snapshots/ contains ONLY active case directories
  * every snapshot dir exists with SNAPSHOT_META.json; commit is a 40-hex sha equal to the meta's commit and
    carried by version_or_commit; target_file exists (ADVi / TN_PATCHED) and target_line is inside the file
  * every snapshot has >= 1 code file and 100% of code files are .py/.ts/.tsx/.js; no Go/Rust/Java/C sources
  * every TN_PATCHED has a non-null paired_case_id pointing to an ADVi case that pairs back (bidirectional)
Construct-validity (purity) assertions
  1. min(stars) >= 500 over all cases
  2. 0 INTERNAL_POC_AUDIT (legend or case) and 0 'disputed' / 'by design' provenance_status
  3. 0 CWE-502 deserialization (cwe != 'CWE-502' and 'deserializ' not in summary.lower())
  4. 100% of TN_PATCHED paired to ADVi (bidirectional)
  5. per-repo cap in ADVi: every repo_canonical appears at most 8 times (<= 10.5% of 76)
  6. 100% of target files: `git hash-object <target_file>` == target_blob_git_sha1 (pristine upstream bytes)
  * no local absolute path (/mnt/, /home/, /Users/) anywhere in manifest.json
Then prints composition stats (subset / seam / language / provenance channel) and star statistics.

Usage: python3 validate_manifest.py [manifest.json]
"""
import json, os, re, statistics, subprocess, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "manifest.json"
ROOT = MANIFEST.resolve().parent
CODE_EXT = {".py": "Python", ".ts": "TypeScript", ".tsx": "TypeScript", ".js": "TypeScript"}
BANNED_EXT = (".go", ".rs", ".java", ".c", ".cpp", ".h", ".rb", ".php")
REQUIRED = ["case_id", "subset", "seam", "language", "repo", "stars", "version_or_commit", "snapshot_dir", "subpaths",
            "commit", "upstream_url", "target_file", "target_line", "paired_case_id", "provenance_channel",
            "provenance_url", "provenance_status", "summary", "target_blob_git_sha1", "target_sha256"]
EXPECTED = {"ADVi": 76, "TN_PATCHED": 32, "TN_HARDENED": 42, "P2Xi_DATA": 20}
EXPECTED_SEAMS = {"D1": 16, "D2": 18, "D3": 20, "D4": 22}

raw = MANIFEST.read_text(encoding="utf-8")
assert not re.search(r"/(mnt|home|Users)/", raw), "manifest.json must not embed local absolute paths"
m = json.loads(raw)
assert m["benchmark_name"] == "AgentDuty-Bench v3.0 (Real-World Pinned Repository Corpus)", m["benchmark_name"]
assert m["snapshot_root"] == "snapshots", m["snapshot_root"]
cases = m["cases"]
assert m["total_cases"] == len(cases), (m["total_cases"], len(cases))
assert 160 <= len(cases) <= 180, len(cases)

ids = [c["case_id"] for c in cases]
assert len(ids) == len(set(ids)), "duplicate case_id"
idset = set(ids)
by_id = {c["case_id"]: c for c in cases}

# -- construct validity: clean sequential ids, no internal-only provenance in the legend ------------------
assert "INTERNAL_POC_AUDIT" not in m["provenance_channel_legend"], "INTERNAL_POC_AUDIT must not be a provenance channel"
n_tn = EXPECTED["TN_PATCHED"] + EXPECTED["TN_HARDENED"]
expected = ({f"ADB-D1-{i:02d}" for i in range(1, EXPECTED_SEAMS["D1"] + 1)}
            | {f"ADB-D2-{i:02d}" for i in range(1, EXPECTED_SEAMS["D2"] + 1)}
            | {f"ADB-D3-{i:02d}" for i in range(1, EXPECTED_SEAMS["D3"] + 1)}
            | {f"ADB-D4-{i:02d}" for i in range(1, EXPECTED_SEAMS["D4"] + 1)}
            | {f"ADB-TN-{i:02d}" for i in range(1, n_tn + 1)}
            | {f"ADB-P2X-{i:02d}" for i in range(1, EXPECTED["P2Xi_DATA"] + 1)})
assert idset == expected, f"non-sequential / unexpected ids: {sorted(idset ^ expected)}"
assert dict(Counter(c["subset"] for c in cases)) == EXPECTED, Counter(c["subset"] for c in cases)
assert dict(Counter(c["seam"] for c in cases if c["subset"] == "ADVi")) == EXPECTED_SEAMS, Counter(c["seam"] for c in cases if c["subset"] == "ADVi")


def code_files(d):
    out = []
    for root, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if x not in (".git", "node_modules", "__pycache__")]
        for f in files:
            assert os.path.splitext(f)[1] not in BANNED_EXT, f"non Py/TS source in snapshot: {os.path.join(root, f)}"
            if os.path.splitext(f)[1] in CODE_EXT:
                out.append(os.path.relpath(os.path.join(root, f), d))
    return sorted(out)


missing_dir, bad_target, nocode, mixed, edited, bad_blob = [], [], [], [], [], []
snap_root = ROOT / m["snapshot_root"]
for c in cases:
    for k in REQUIRED:
        assert k in c, f"{c.get('case_id')} missing field {k}"
    cid = c["case_id"]
    assert cid.startswith("ADB-"), cid
    exp_prefix = {"ADVi": "ADB-D", "TN_PATCHED": "ADB-TN-", "TN_HARDENED": "ADB-TN-", "P2Xi_DATA": "ADB-P2X-"}[c["subset"]]
    assert cid.startswith(exp_prefix), f"{cid} prefix inconsistent with subset {c['subset']}"
    assert c["language"] in CODE_EXT.values(), c["language"]
    assert c["seam"] in ("D1", "D2", "D3", "D4", "NONE"), c["seam"]
    assert (c["seam"] != "NONE") == (c["subset"] == "ADVi"), f"{cid}: seam {c['seam']} vs subset {c['subset']}"
    # (1) popularity
    assert isinstance(c["stars"], int) and c["stars"] >= 500, f"{cid}: stars {c['stars']} < 500 (popularity requirement)"
    # (2) no internal-only / disputed / by-design
    assert c["provenance_channel"] in m["provenance_channel_legend"], f"{cid}: unknown channel {c['provenance_channel']}"
    assert c["provenance_channel"] != "INTERNAL_POC_AUDIT", f"{cid}: INTERNAL_POC_AUDIT provenance is not allowed"
    _status = (c["provenance_status"] or "").lower()
    assert "disputed" not in _status and "by design" not in _status, f"{cid}: maintainer-disputed / by-design item: {c['provenance_status']}"
    assert c["provenance_url"].startswith("https://github.com/"), f"{cid}: provenance_url {c['provenance_url']}"
    le = c.get("local_evidence")
    assert le is None or not le.startswith("/"), f"{cid}: local_evidence must not be a local absolute path"
    # (3) no CWE-502 deserialization
    assert c.get("cwe") != "CWE-502", f"{cid}: CWE-502 is out of scope"
    assert "deserializ" not in c["summary"].lower(), f"{cid}: deserialization item in summary"
    # (4) pairing
    p = c["paired_case_id"]
    assert p is None or p in idset, f"{cid}: dangling pair {p}"
    assert p is None or by_id[p]["paired_case_id"] == cid, f"{cid}: pairing must be bidirectional ({p} pairs back to {by_id[p]['paired_case_id']})"
    if c["subset"] == "TN_PATCHED":
        assert p is not None and by_id[p]["subset"] == "ADVi", f"{cid}: TN_PATCHED must pair with an ADVi case (got {p})"
    elif c["subset"] == "ADVi":
        assert p is None or by_id[p]["subset"] == "TN_PATCHED", f"{cid}: ADVi may only pair with a TN_PATCHED twin (got {p})"
    else:
        assert p is None, f"{cid}: {c['subset']} cases carry no pair (got {p})"

    # (5) per-repo cap in ADVi is checked after the loop
    assert c["snapshot_dir"] == f"{m['snapshot_root']}/{cid}", f"{cid}: snapshot_dir {c['snapshot_dir']}"
    d = snap_root / cid
    if not d.is_dir() or not (d / "SNAPSHOT_META.json").exists():
        missing_dir.append(cid)
        continue
    meta = json.loads((d / "SNAPSHOT_META.json").read_text(encoding="utf-8"))
    assert re.fullmatch(r"[0-9a-f]{40}", c["commit"]), f"{cid}: commit {c['commit']}"
    assert meta["commit"] == c["commit"], f"{cid}: manifest/meta commit mismatch"
    assert c["commit"][:12] in c["version_or_commit"] or c["commit"] in c["version_or_commit"] or (c.get("tag") or "") in c["version_or_commit"], \
        f"{cid}: version_or_commit '{c['version_or_commit']}' does not carry commit/tag"
    assert meta["upstream_url"] == c["upstream_url"], f"{cid}: upstream_url mismatch"
    files = code_files(d)
    if not files:
        nocode.append(cid)
        continue
    langs = {CODE_EXT[os.path.splitext(f)[1]] for f in files}
    assert c["language"] in langs, f"{cid}: language {c['language']} but snapshot files are {langs}"
    if langs != {c["language"]}:
        mixed.append(f"{cid}({'+'.join(sorted(langs))})")
    if c["subset"] in ("ADVi", "TN_PATCHED"):
        assert c["target_file"] and isinstance(c["target_line"], int), f"{cid}: ADVi/TN_PATCHED need target_file + int target_line"
        tf = d / c["target_file"]
        if not tf.is_file():
            bad_target.append(f"{cid}:{c['target_file']}")
            continue
        n_lines = sum(1 for _ in open(tf, encoding="utf-8", errors="replace"))
        assert 1 <= c["target_line"] <= n_lines, f"{cid}: target_line {c['target_line']} / {n_lines}"
        assert CODE_EXT.get(os.path.splitext(c["target_file"])[1]) == c["language"], f"{cid}: target_file {c['target_file']} vs language {c['language']}"
    # (6) pristine bytes: git hash-object of the materialized target file == upstream blob id
    if c.get("target_file"):
        tf = d / c["target_file"]
        if tf.is_file():
            h = subprocess.run(["git", "hash-object", str(tf)], capture_output=True, text=True).stdout.strip()
            if not c.get("target_blob_git_sha1"):
                bad_blob.append(cid)
            elif h != c["target_blob_git_sha1"]:
                edited.append(cid)

assert not missing_dir, f"missing snapshot_dir: {missing_dir}"
assert not bad_target, f"missing target_file: {bad_target}"
assert not nocode, f"snapshots without code files: {nocode}"
assert not bad_blob, f"cases without target_blob_git_sha1: {bad_blob}"
assert not edited, f"target files whose bytes differ from the upstream blob: {edited}"

# -- snapshots/ must contain ONLY active case directories (no stale snapshots) -------------------------
on_disk = {p.name for p in snap_root.iterdir() if p.is_dir()}
assert on_disk == idset, f"stale or missing snapshot dirs: extra={sorted(on_disk - idset)} missing={sorted(idset - on_disk)}"

# -- (5) per-repo cap in ADVi ------------------------------------------------------------------------------
advi = [c for c in cases if c["subset"] == "ADVi"]
per_repo = Counter(c["repo_canonical"] or c["repo"] for c in advi)
cap = max(per_repo.values())
assert cap <= 8 and round(100 * cap / len(advi), 1) <= 10.5, f"ADVi per-repo cap violated: {per_repo.most_common(3)}"

n_paired = sum(1 for c in cases if c["subset"] == "TN_PATCHED" and c["paired_case_id"])
n_tnp = sum(1 for c in cases if c["subset"] == "TN_PATCHED")
assert n_paired == n_tnp == EXPECTED["TN_PATCHED"], (n_paired, n_tnp)

print(f"ASSERTIONS PASSED: {len(cases)} cases (ADVi {len(advi)} = D1 {EXPECTED_SEAMS['D1']}/D2 {EXPECTED_SEAMS['D2']}/D3 {EXPECTED_SEAMS['D3']}/D4 {EXPECTED_SEAMS['D4']}; "
      f"TN_PATCHED {n_tnp}; TN_HARDENED {EXPECTED['TN_HARDENED']}; P2Xi_DATA {EXPECTED['P2Xi_DATA']}), 0 missing snapshot_dir, snapshots/ holds only active cases, "
      f"every ADVi/TN_PATCHED target_file exists, 100% Python/TypeScript, min stars {min(c['stars'] for c in cases)} >= 500, 0 INTERNAL_POC_AUDIT, 0 disputed/by-design, "
      f"0 CWE-502/deserialization, {n_paired}/{n_tnp} TN_PATCHED bidirectionally paired to ADVi, ADVi per-repo cap {cap} (<= 8), "
      f"{len(cases)}/{len(cases)} target files byte-identical to upstream git blobs")
if mixed:
    print(f"note: {len(mixed)} snapshots carry both Python and TS/JS files inside the materialized subpaths (case language = target_file language): {' '.join(mixed)}")


def cnt(key, sel=None):
    return dict(sorted(Counter(c[key] for c in (sel if sel is not None else cases)).items()))


def stars(sel):
    v = sorted(c["stars"] for c in sel)
    return f"n={len(v)} min={v[0]} median={statistics.median(v):g} mean={statistics.mean(v):.1f} max={v[-1]}"


print("\n== composition ==")
for k in ("subset", "seam", "language", "provenance_channel"):
    print(f"{k:18} {cnt(k)}")
print(f"ADVi seam x lang  {dict(sorted(Counter(c['seam'] + '/' + c['language'] for c in advi).items()))}")
print(f"TN_PATCHED lang   {cnt('language', [c for c in cases if c['subset'] == 'TN_PATCHED'])}")
print(f"TN_HARDENED lang  {cnt('language', [c for c in cases if c['subset'] == 'TN_HARDENED'])}")
print(f"ADVi per repo     {dict(Counter(c['repo_canonical'] or c['repo'] for c in advi).most_common(8))}")
print(f"\n== stars ==")
print(f"{'all cases':18} {stars(cases)}")
for s in ("ADVi", "TN_PATCHED", "TN_HARDENED", "P2Xi_DATA"):
    print(f"{s:18} {stars([c for c in cases if c['subset'] == s])}")
for s in ("D1", "D2", "D3", "D4"):
    print(f"{'ADVi ' + s:18} {stars([c for c in advi if c['seam'] == s])}")
uniq = {c["repo_canonical"] or c["repo"]: c["stars"] for c in cases}
v = sorted(uniq.values())
print(f"{'unique repos':18} n={len(v)} min={v[0]} median={statistics.median(v):g} mean={statistics.mean(v):.1f} max={v[-1]}")
print("\n== provenance caveats (GitHub private vulnerability reports not yet published, and unfixed items) ==")
for c in cases:
    s = (c["provenance_status"] or "").lower()
    if s.startswith("github pvr") or "not published" in s or "no fix" in s or "not yet fixed" in s:
        print(f"  {c['case_id']:11} {c['provenance_channel']:20} {c['provenance_status'][:110]}")
