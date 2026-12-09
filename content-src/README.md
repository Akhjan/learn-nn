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
and that each lesson has math, code and explanation problems. Needs `numpy`.

Content is original. Resource links point to the anchor books/videos; nothing copyrighted
is copied. `lesson-np-arrays` and `lesson-np-broadcasting` predate this folder and live
only as JSON.
