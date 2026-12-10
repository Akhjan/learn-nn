#!/usr/bin/env python3
"""Review error reports the app writes to Firestore (see LearnNN/App/ErrorReporter.swift).

    .venv/bin/python errors.py                       # pending reports, newest first
    .venv/bin/python errors.py --status testing      # or solved, or all
    .venv/bin/python errors.py show <id>             # everything in one report
    .venv/bin/python errors.py mark <id> testing --note "fixed in a1b2c3, check on iPhone"
    .venv/bin/python errors.py mark <id> solved

Reports live at users/{uid}/errorReports/{id} with status pending → testing → solved.
<id> may be the first few characters of a report id.

Credentials: the same service account key as publish.py, kept OUT of the repo:
  --key PATH, $LEARNNN_FIREBASE_KEY, ~/.config/learnnn/firebase-admin.json
"""
import argparse, datetime, os, pathlib, sys

DEFAULT_KEY = pathlib.Path("~/.config/learnnn/firebase-admin.json").expanduser()
STATUSES = ("pending", "testing", "solved")


def client(key_arg):
    import firebase_admin
    from firebase_admin import credentials, firestore
    key = pathlib.Path(key_arg or os.environ.get("LEARNNN_FIREBASE_KEY") or DEFAULT_KEY).expanduser()
    if not key.exists():
        sys.exit(f"No service account key at {key}")
    firebase_admin.initialize_app(credentials.Certificate(str(key)))
    return firestore.client()


def when(doc):
    ms = doc.get("createdAtMs") or 0
    return datetime.datetime.fromtimestamp(ms / 1000).strftime("%Y-%m-%d %H:%M")


def all_reports(db):
    return sorted(db.collection_group("errorReports").stream(),
                  key=lambda d: d.to_dict().get("createdAtMs") or 0, reverse=True)


def find(db, prefix):
    hits = [d for d in all_reports(db) if d.id.lower().startswith(prefix.lower())]
    if len(hits) != 1:
        sys.exit(f"{len(hits)} reports match {prefix!r}; give more of the id.")
    return hits[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key")
    ap.add_argument("--status", default="pending", choices=STATUSES + ("all",))
    ap.add_argument("command", nargs="?", default="list", choices=("list", "show", "mark"))
    ap.add_argument("id", nargs="?")
    ap.add_argument("new_status", nargs="?", choices=STATUSES)
    ap.add_argument("--note")
    args = ap.parse_args()
    db = client(args.key)

    if args.command == "list":
        rows = [d for d in all_reports(db) if args.status == "all" or d.to_dict().get("status") == args.status]
        for d in rows:
            r = d.to_dict()
            print(f"{d.id[:8]}  {when(r)}  {r.get('status', '?'):8} {r.get('platform', '?'):6} "
                  f"[{r.get('area', '?')}] {r.get('message', '')}")
        print(f"\n{len(rows)} {args.status} report(s)")
    elif args.command == "show":
        if not args.id:
            sys.exit("show needs a report id")
        d = find(db, args.id)
        for k, v in sorted(d.to_dict().items()):
            print(f"{k:12} {v}")
        print(f"{'path':12} {d.reference.path}")
    else:
        if not (args.id and args.new_status):
            sys.exit("mark needs a report id and a status: pending, testing or solved")
        from firebase_admin import firestore
        d = find(db, args.id)
        update = {"status": args.new_status, "statusChangedAt": firestore.SERVER_TIMESTAMP}
        if args.note:
            update["note"] = args.note
        d.reference.update(update)
        print(f"{d.id[:8]} → {args.new_status}")


if __name__ == "__main__":
    main()
