# LearnNN

Personal iOS + macOS app for going from NumPy to Transformers, math and code together.
Single user, no backend.

## Architecture

| Piece | Choice | Where |
|---|---|---|
| UI | SwiftUI, one multiplatform target (iPhone, iPad, Mac) | `LearnNN/Views` |
| Storage | SwiftData: topic progress, FSRS cards, attempts, self-explanations | `LearnNN/Models/StudyModels.swift` |
| Sync | Local-only for now (free Personal Team can't sign iCloud). CloudKit via SwiftData (`iCloud.ax74n.LearnNN`) is behind `Persistence.iCloudSyncEnabled` | `Persistence.makeContainer()` |
| Content | Bundled JSON (Markdown + LaTeX fields): curriculum graph + one file per lesson | `LearnNN/Content/Data` |
| Math rendering | marked + KaTeX in a WKWebView (from jsDelivr, cached) | `Views/MarkdownMathView.swift` |
| Spaced repetition | FSRS-5 on device, ratings derived from correctness + hint use | `Scheduling/FSRS.swift` |
| Reviews | Interleaved queue, fresh problem from each topic's review pool | `Scheduling/ReviewQueue.swift` |
| AI tutor | Claude Messages API, hints-only system prompt, key in Keychain | `Tutor/` |
| Code exercises | Pyodide (Python + NumPy in WebAssembly) in a hidden WKWebView, tests are Python asserts | `CodeRunner/` |

Lesson loop (`Views/LessonView.swift`): intro, worked example (step by step), faded example
(fill the blanks), practice until N right in a row, typed self-explanation (tutor or rubric
self-check), then the topic is mastered and gets an FSRS card.

## Build

1. Open `LearnNN.xcodeproj` in Xcode 26.
2. Signing & Capabilities: pick your team. No iCloud or Push capability is needed: progress is
   stored on each device for now, so a free Personal Team can sign it (free-team installs
   expire after 7 days; rerun from Xcode). To turn iCloud sync back on with a paid Apple
   Developer account, set `Persistence.iCloudSyncEnabled = true` in
   `Models/StudyModels.swift`, add the iCloud capability with CloudKit container
   `iCloud.ax74n.LearnNN` and the Push Notifications capability, and add Background Modes →
   Remote notifications (see the comment on `iCloudSyncEnabled` for the exact keys).
3. Run on "My Mac" or an iPhone simulator.
4. Settings tab: paste an Anthropic API key to turn on the AI tutor (optional).

First code run downloads Pyodide + NumPy (~15 MB) and needs internet once.

## Adding content

Add a topic to `Content/Data/curriculum.json` (`prerequisites` drive the map), then a
`lesson-<name>.json` matching the `Lesson` struct in `Content/ContentModels.swift`.
File names must be unique across the folder (Xcode copies resources flat).
Lessons from stage 1 and 2 onward are authored in `content-src/` (Python sources plus a
validator that runs every code problem's reference solution against its tests); see
`content-src/README.md`. A lesson's optional `resources` list links the matching book
chapter, video or problem set, shown under "Go deeper" on the intro screen.

## Not built yet

Diagnostic placement test, FIRe implicit review credit, streak freezes, visual widgets,
Parsons problems, syntax highlighting, offline KaTeX/Pyodide bundles, unit tests target.
