"""Build lesson JSON from lessons/*.py and validate them.

Each lesson file defines LESSON (a dict) using the helpers below. Checks:
schema matches the Swift Lesson struct, ids unique across all lessons, every code
problem's reference solution passes its tests and the starter code fails them,
every math answer matches itself, faded blanks are present.
"""
import json, re, sys, pathlib, textwrap, traceback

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


STUB = ("{ind}# Your code goes here. Indent every line by {n} spaces.\n"
        "{ind}return None  # replace None with your answer")


def _stub(starter):
    """Replace placeholder `pass` lines with a stub that returns None."""
    def rep(m):
        ind = m.group(1)
        return STUB.format(ind=ind, n=len(ind))
    return re.sub(r"^([ \t]*)pass[ \t]*$", rep, starter, flags=re.M)


def _compose(prompt, inputs, returns, example, tools):
    """Build the full prompt: task, inputs, return value, a worked call, allowed tools."""
    parts = [prompt.strip()]
    if inputs:
        parts.append("**Inputs**\n\n" + "\n".join(f"- `{n}`: {d}" for n, d in inputs))
    if returns:
        parts.append("**Returns** " + returns)
    if example:
        setup, call, expected, *label = example
        setup = textwrap.dedent(setup).strip("\n")
        label = label[0] if label else "returns"
        code = (setup + "\n" if setup else "") + call + f"\n# {label} " + expected
        parts.append("**Example**\n\n```python\n" + code + "\n```")
    if tools:
        parts.append("**Tools you may need**\n\n" + "\n".join(f"- {t}" for t in tools))
    return "\n\n".join(parts)


def C(id, prompt, starter, tests, solution, hints=None, note=None,
      inputs=None, returns=None, example=None, tools=None):
    starter = _stub(textwrap.dedent(starter).lstrip("\n"))
    tests = textwrap.dedent(tests).lstrip("\n")
    solution = textwrap.dedent(solution).strip("\n")
    p = {"id": id, "kind": "code", "prompt": _compose(prompt, inputs, returns, example, tools),
         "starterCode": starter, "tests": tests, "_ref": solution,
         "_spec": {"inputs": inputs, "returns": returns, "example": example}}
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


def same(a, b):
    import numpy as np
    if isinstance(b, (tuple, list)) and not isinstance(a, np.ndarray):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if b is None or isinstance(b, (bool, str)):
        return a == b
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.allclose(a, b, atol=1e-3)


def check_example(ref, example):
    import numpy as np
    setup, call, expected = example[:3]
    ns = {}
    try:
        exec(compile(ref, "<ref>", "exec"), ns)
        exec("import numpy as np\n" + textwrap.dedent(setup), ns)
        got = eval(call, ns)
        want = eval(expected, {"np": np})
        return same(got, want)
    except Exception:
        traceback.print_exc(limit=2)
        return False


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
                spec = p.get("_spec", {})
                if not (spec.get("inputs") and spec.get("returns") and spec.get("example")):
                    errors.append(f"{p['id']}: code problem needs inputs, returns and example")
                elif not check_example(p["_ref"], spec["example"]):
                    errors.append(f"{p['id']}: example output doesn't match the reference solution")
                if re.search(r"^\s*pass\s*$", p["starterCode"], re.M):
                    errors.append(f"{p['id']}: starter still has a bare `pass`")
                try:
                    compile(p["starterCode"], "<starter>", "exec")
                except SyntaxError as e:
                    errors.append(f"{p['id']}: starter doesn't parse: {e}")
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
