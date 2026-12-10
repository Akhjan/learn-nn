#!/usr/bin/env python3
"""Publish lessons, the curriculum and feed cards to Firestore, so the app picks them up
on its next launch without a new build.

    .venv/bin/python publish.py --dry-run   # validate and show what would change
    .venv/bin/python publish.py             # validate, then upload what changed

Steps:
  1. Runs build.py (every lesson validated, out/*.json written). Stops on any error.
  2. Copies out/*.json into LearnNN/Content/Data so the bundled fallback matches
     (skip with --no-copy).
  3. Checks the full set the app reads: curriculum.json, every lesson-*.json and every
     feed-*.json, for valid JSON, missing lesson files and duplicate ids.
  4. Compares hashes with the published manifest and, in one atomic commit, writes the
     changed files, deletes removed ones and bumps the manifest version.

Firestore layout (what LearnNN/Content/ContentUpdater.swift reads):
  content/manifest               { version, publishedAtMs, files: { name: { hash, kind } } }
  content/manifest/files/<name>  { name, kind, hash, json }

Credentials: a Firebase service account key, kept OUT of the repo. Looked up in order:
  --key PATH, $LEARNNN_FIREBASE_KEY, ~/.config/learnnn/firebase-admin.json
"""
import argparse, hashlib, json, os, pathlib, shutil, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent
APP = ROOT.parent / "LearnNN" / "Content"
DATA, FEED = APP / "Data", APP / "Feed"
PROJECT = "learn-nn-5e006"
DEFAULT_KEY = pathlib.Path("~/.config/learnnn/firebase-admin.json").expanduser()
CARD_KINDS = {"tidbit", "code", "myth", "history", "peek", "quiz"}


def fail(msg):
    print(f"\n✗ {msg}")
    sys.exit(1)


# ---------- 1-3. build, copy, validate ----------

def run_build():
    print("Running build.py …")
    r = subprocess.run([sys.executable, str(ROOT / "build.py")], cwd=ROOT)
    if r.returncode != 0:
        fail("build.py reported errors; nothing was published.")


def copy_out():
    files = sorted((ROOT / "out").glob("*.json"))
    for f in files:
        shutil.copy2(f, DATA / f.name)
    print(f"Copied {len(files)} lesson files into {DATA.relative_to(ROOT.parent)}")


def collect():
    """Returns {name: (kind, minified_json)} for everything the app loads."""
    errors, files = [], {}

    def load(path, kind):
        try:
            obj = json.loads(path.read_text())
        except Exception as e:
            errors.append(f"{path.name}: not valid JSON ({e})")
            return None
        files[path.stem] = (kind, json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
        return obj

    cur = load(DATA / "curriculum.json", "curriculum") or {"stages": [], "topics": []}
    lessons = {p.stem: load(p, "lesson") for p in sorted(DATA.glob("lesson-*.json"))}
    topic_ids = [t["id"] for t in cur.get("topics", [])]
    if len(topic_ids) != len(set(topic_ids)):
        errors.append("curriculum.json: duplicate topic ids")
    stage_ids = {s["id"] for s in cur.get("stages", [])}
    referenced = set()
    for t in cur.get("topics", []):
        if t.get("stageID") not in stage_ids:
            errors.append(f"curriculum.json: topic {t['id']} has unknown stage {t.get('stageID')}")
        for pre in t.get("prerequisites", []):
            if pre not in topic_ids:
                errors.append(f"curriculum.json: topic {t['id']} needs unknown prerequisite {pre}")
        lf = t.get("lessonFile")
        if lf:
            referenced.add(lf)
            if lf not in lessons:
                errors.append(f"curriculum.json: topic {t['id']} points at missing {lf}.json")
    for name in sorted(set(lessons) - referenced):
        print(f"  note: {name}.json isn't used by any topic (published anyway)")

    seen = {}
    for p in sorted(FEED.glob("feed-*.json")):
        obj = load(p, "feed")
        if obj is None:
            continue
        for c in obj.get("cards", []):
            cid = c.get("id")
            for key in ("id", "kind", "stageID", "title"):
                if not c.get(key):
                    errors.append(f"{p.name}: card {cid} has no {key}")
            if c.get("kind") not in CARD_KINDS:
                errors.append(f"{p.name}: card {cid} has unknown kind {c.get('kind')}")
            if c.get("kind") == "quiz":
                opts, ans = c.get("options") or [], c.get("answer")
                if len(opts) < 2 or not isinstance(ans, int) or not 0 <= ans < len(opts):
                    errors.append(f"{p.name}: quiz {cid} has bad options/answer")
            if cid in seen:
                errors.append(f"{p.name}: card id {cid} also used in {seen[cid]}")
            seen[cid] = p.name

    for name, (_, js) in files.items():
        if len(js.encode()) > 900_000:
            errors.append(f"{name}: {len(js) // 1000} KB is too close to Firestore's 1 MB document limit")
    if errors:
        for e in errors:
            print("  -", e)
        fail("Content has errors; nothing was published.")
    print(f"Validated {len(files)} files: 1 curriculum, {len(lessons)} lessons, "
          f"{sum(k == 'feed' for k, _ in files.values())} feed files ({len(seen)} cards)")
    return files


# ---------- 4. Firestore ----------

def session(key_arg):
    key = pathlib.Path(key_arg or os.environ.get("LEARNNN_FIREBASE_KEY") or DEFAULT_KEY).expanduser()
    if not key.exists():
        fail(f"No service account key at {key}.\n  Create one in Firebase console → Project settings → "
             f"Service accounts → Generate new private key,\n  then save it there (outside the repo).")
    try:
        from google.oauth2 import service_account
        from google.auth.transport.requests import AuthorizedSession
    except ImportError:
        fail("Missing packages. Run: python3 -m venv .venv && .venv/bin/pip install numpy google-auth requests")
    creds = service_account.Credentials.from_service_account_file(
        str(key), scopes=["https://www.googleapis.com/auth/datastore"])
    project = json.loads(key.read_text()).get("project_id")
    if project != PROJECT:
        fail(f"Key is for project {project}, expected {PROJECT}.")
    return AuthorizedSession(creds), f"projects/{PROJECT}/databases/(default)/documents"


def to_value(v):
    if isinstance(v, bool): return {"booleanValue": v}
    if isinstance(v, int): return {"integerValue": str(v)}
    if isinstance(v, str): return {"stringValue": v}
    if isinstance(v, dict): return {"mapValue": {"fields": {k: to_value(x) for k, x in v.items()}}}
    raise TypeError(type(v))


def from_value(v):
    if "integerValue" in v: return int(v["integerValue"])
    if "stringValue" in v: return v["stringValue"]
    if "mapValue" in v: return {k: from_value(x) for k, x in v["mapValue"].get("fields", {}).items()}
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="validate and compare, upload nothing")
    ap.add_argument("--no-build", action="store_true", help="skip build.py")
    ap.add_argument("--no-copy", action="store_true", help="don't copy out/*.json into the app bundle folder")
    ap.add_argument("--key", help="path to the service account JSON")
    args = ap.parse_args()

    if not args.no_build:
        run_build()
    if not args.no_copy and not args.no_build:
        copy_out()
    files = collect()
    local = {n: {"hash": hashlib.sha256(js.encode()).hexdigest(), "kind": k} for n, (k, js) in files.items()}

    if args.dry_run and not (args.key or os.environ.get("LEARNNN_FIREBASE_KEY") or DEFAULT_KEY.exists()):
        print("\nDry run without a key: validation passed, can't compare with what's published.")
        return

    http, base = session(args.key)
    r = http.get(f"https://firestore.googleapis.com/v1/{base}/content/manifest")
    if r.status_code == 404:
        remote, version = {}, 0
    elif r.ok:
        fields = r.json().get("fields", {})
        remote = from_value(fields.get("files", {"mapValue": {}})) or {}
        version = from_value(fields.get("version", {"integerValue": "0"})) or 0
    else:
        fail(f"Reading the manifest failed: {r.status_code} {r.text[:300]}")

    changed = sorted(n for n in local if remote.get(n) != local[n])
    removed = sorted(set(remote) - set(local))
    print(f"\nPublished version {version}: {len(changed)} changed, {len(removed)} removed")
    for n in changed: print(f"  {'+' if n not in remote else '~'} {n}")
    for n in removed: print(f"  - {n}")
    if not changed and not removed:
        print("Nothing to publish.")
        return
    if args.dry_run:
        print("Dry run: nothing uploaded.")
        return

    new_version = version + 1
    writes = []
    for n in changed:
        kind, js = files[n]
        writes.append({"update": {"name": f"{base}/content/manifest/files/{n}", "fields": {
            k: to_value(v) for k, v in {"name": n, "kind": kind, "hash": local[n]["hash"],
                                        "json": js, "version": new_version}.items()}}})
    for n in removed:
        writes.append({"delete": f"{base}/content/manifest/files/{n}"})
    writes.append({"update": {"name": f"{base}/content/manifest", "fields": {
        "version": to_value(new_version),
        "publishedAtMs": to_value(int(time.time() * 1000)),
        "files": to_value(local)}}})
    r = http.post(f"https://firestore.googleapis.com/v1/{base}:commit", json={"writes": writes})
    if not r.ok:
        fail(f"Commit failed: {r.status_code} {r.text[:500]}")
    print(f"\n✓ Published version {new_version}. Devices pick it up on their next launch "
          f"(or Settings → Lessons and cards → Check for updates).")


if __name__ == "__main__":
    main()
