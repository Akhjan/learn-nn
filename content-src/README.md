# Lesson sources

Lessons are authored as Python files (raw strings make Markdown + LaTeX painless) and
compiled to the JSON the app bundles.

```
cd content-src
python3 build.py          # writes out/*.json and validates every lesson
cp out/*.json ../LearnNN/Content/Data/
```

`build.py` checks the schema against the Swift `Lesson` struct, unique problem ids, that
every code problem's reference solution passes its tests and the starter code fails them,
and that each lesson has math, code and explanation problems. Needs `numpy`
(`.venv/bin/python build.py` on Akjan's Mac).

## Teaching style

Every lesson follows [STYLE.md](STYLE.md): concept-first intros (why, tiny numbers, notation card, NumPy,
where it fits) and a drill ladder where each code drill says what it's for and explains its solution.

## Every code problem must say exactly what it gets and returns

Learners got stuck on *what an exercise was asking* (undefined `N`, `c`, `d`, unknown types),
so `C(...)` takes a spec and the build refuses a code problem without one:

- `inputs=[(name, description), ...]`: each argument's type, shape and meaning. Define every
  symbol (`N`, `d`, `k`, ...) the first time it appears.
- `returns="..."`: type, shape and meaning of the result.
- `example=(setup, call, expected)`: a tiny concrete call. The build runs the reference
  solution on it and fails if the result differs from `expected`.
- `tools=[...]` (optional): any NumPy function or idiom the solution needs that the lesson
  (or an earlier one) hasn't taught, explained in one line. Don't use notation or NumPy
  features before a lesson teaches them; if you must, explain them here.

Starter code is written with `pass`; the build swaps it for a stub that returns `None`
(`return None  # replace None with your answer`), so learners never hit indentation
errors from a stray `pass`. Math problems also must not use undefined notation: define it in
the lesson intro or in the prompt.

Content is original. Resource links point to the anchor books/videos; nothing copyrighted
is copied.

## Publishing without a new build

`publish.py` pushes the curriculum, every lesson and every feed file to Firestore. The app
checks on launch (when signed in), downloads only what changed, keeps it for offline use,
and falls back to the bundled JSON for anything it can't get.

```
cd content-src
python3 -m venv .venv && .venv/bin/pip install numpy google-auth requests   # once
.venv/bin/python publish.py --dry-run   # build, validate, show what would change
.venv/bin/python publish.py             # same, then upload in one atomic commit
```

It runs `build.py` first and stops on any error, copies `out/*.json` into
`LearnNN/Content/Data` so the bundled fallback matches, then validates the whole set
(curriculum links, duplicate card ids, quiz answers) before uploading.

Credentials: a Firebase service account key saved at `~/.config/learnnn/firebase-admin.json`
(or pass `--key`, or set `LEARNNN_FIREBASE_KEY`). Never put it in the repo. Create it in
Firebase console → Project settings → Service accounts → Generate new private key.

Once content is published, the published copy wins over the bundled one on devices that
have downloaded it. After editing lessons, publish; rebuilding the app alone won't replace
published content. Settings → Lessons and cards → "Use built-in content" resets a device.
Firestore rules for `content/**` are in `../firestore.rules`.
