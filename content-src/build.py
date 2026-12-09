"""Build lesson JSON from lessons/*.py and validate them.

Each lesson file defines LESSON (a dict) using the helpers below. Checks:
schema matches the Swift Lesson struct, ids unique across all lessons, every code
problem's reference solution passes its tests and the starter code fails them,
every math answer matches itself, faded blanks are present.
"""
import json, sys, pathlib, textwrap, traceback

ROOT = pathlib.Path(__file__).parent
OUT = ROOT / "out"


def M(id, prompt, value, accepted=None, tol=None, hints=None, solution=None):
    a = {"value": str(value)}
    if accepted: a["accepted"] = [str(x) for x in accepted]
    if tol is not None: a["tolerance"] = tol
    p = {"id": id, "kind": "math", "prompt": prompt, "answer": a}
    if hints: p["hints"] = hints
    if solution: p["solution"] = solution
    return p


def C(id, prompt, starter, tests, solution, hints=None, note=None):
    starter = textwrap.dedent(starter).lstrip("\n")
    tests = textwrap.dedent(tests).lstrip("\n")
    solution = textwrap.dedent(solution).strip("\n")
    p = {"id": id, "kind": "code", "prompt": prompt, "starterCode": starter, "tests": tests,
         "_ref": solution}
    if hints: p["hints"] = hints
    sol = "```python\n" + solution + "\n```"
    if note: sol += "\n\n" + note
    p["solution"] = sol
    return p


def E(id, prompt, rubric, hints=None, solution=None):
    p = {"id": id, "kind": "explanation", "prompt": prompt, "rubric": rubric}
    if hints: p["hints"] = hints
    if solution: p["solution"] = solution
    return p


def blank(text, value, accepted=None, tol=None):
    b = {"value": str(value)}
    if accepted: b["accepted"] = [str(x) for x in accepted]
    if tol is not None: b["tolerance"] = tol
    return {"text": text, "blank": b}


def step(text):
    return {"text": text}


def R(title, url, kind, note=None):
    r = {"title": title, "url": url, "kind": kind}
    if note: r["note"] = note
    return r


def run(code, tests):
    ns = {}
    exec(compile(code, "<code>", "exec"), ns)
    exec(compile(tests, "<tests>", "exec"), ns)


def normalize(s):
    return "".join(s.lower().split())


def check_lesson(L, errors, seen_ids):
    name = L.get("topicID", "?")
    req = ["topicID", "intro", "workedExample", "fadedExample", "practice", "reviewPool", "selfExplanation"]
    for k in req:
        if k not in L: errors.append(f"{name}: missing {k}")
    we = L["workedExample"]
    assert set(we) <= {"title", "problem", "steps"} and we["steps"], name
    fe = L["fadedExample"]
    if not any("blank" in s for s in fe["steps"]): errors.append(f"{name}: faded example has no blanks")
    for r in L.get("resources", []):
        if not r["url"].startswith("https://"): errors.append(f"{name}: bad url {r['url']}")
        if r["kind"] not in ("read", "watch", "practice"): errors.append(f"{name}: bad kind {r['kind']}")
    se = L["selfExplanation"]
    assert se["prompt"] and len(se["rubric"]) >= 3, name
    kinds = set()
    for group in ("practice", "reviewPool"):
        if len(L[group]) < 5: errors.append(f"{name}: only {len(L[group])} {group} problems")
        for p in L[group]:
            kinds.add(p["kind"])
            if p["id"] in seen_ids: errors.append(f"{name}: duplicate id {p['id']}")
            seen_ids.add(p["id"])
            if p["kind"] == "math":
                assert p.get("answer"), p["id"]
                if not p.get("solution"): errors.append(f"{p['id']}: math problem without solution")
            elif p["kind"] == "code":
                try:
                    run(p["_ref"], p["tests"])
                except Exception:
                    errors.append(f"{p['id']}: reference solution fails tests\n" + traceback.format_exc(limit=2))
                try:
                    run(p["starterCode"], p["tests"])
                    errors.append(f"{p['id']}: starter code passes tests")
                except Exception:
                    pass
            elif p["kind"] == "explanation":
                if not p.get("rubric"): errors.append(f"{p['id']}: no rubric")
            if not p.get("hints"): errors.append(f"{p['id']}: no hints")
    for k in ("math", "code", "explanation"):
        if k not in kinds: errors.append(f"{name}: no {k} problem")


def strip_private(obj):
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def main():
    OUT.mkdir(exist_ok=True)
    errors, seen = [], set()
    helpers = dict(M=M, C=C, E=E, blank=blank, step=step, R=R)
    files = sorted((ROOT / "lessons").glob("*.py"))
    only = sys.argv[1:]
    for f in files:
        ns = dict(helpers)
        exec(compile(f.read_text(), str(f), "exec"), ns)
        L = ns["LESSON"]
        n_before = len(errors)
        check_lesson(L, errors, seen)
        out = OUT / (ns["FILE"] + ".json")
        out.write_text(json.dumps(strip_private(L), indent=2, ensure_ascii=False) + "\n")
        np_ = len(L["practice"]); nr = len(L["reviewPool"])
        print(f"{'OK ' if len(errors) == n_before else 'ERR'} {ns['FILE']}: {np_} practice, {nr} review")
    for e in errors: print("  -", e)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
