import SwiftUI

struct ProblemOutcome {
    var correct: Bool
    var usedHint: Bool
    var response: String
}

/// One problem of any kind (math / code / explanation), with hints and checking.
/// Parent views give it `.id(problem.id)` so state resets between problems.
struct ProblemView: View {
    let problem: Problem
    let topicTitle: String
    var onFinish: (ProblemOutcome) -> Void

    @State private var answer = ""
    @State private var code = ""
    @State private var result: Bool?
    @State private var hints: [String] = []
    @State private var hintLoading = false
    @State private var hintError: String?
    @State private var running = false
    @State private var runResult: PyodideRunner.RunResult?
    @State private var rubricChecks: Set<Int> = []
    @State private var tutorFeedback: String?
    @State private var grading = false

    private let tutor = ClaudeTutor()

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            MarkdownMathView(markdown: problem.prompt)

            switch problem.kind {
            case .math: mathInput
            case .code: codeInput
            case .explanation: explanationInput
            }

            hintSection

            if let result {
                resultBanner(result)
            }
        }
        .onAppear { if code.isEmpty { code = problem.starterCode ?? "" } }
    }

    // MARK: Inputs

    private var mathInput: some View {
        HStack {
            TextField("Your answer", text: $answer)
                .textFieldStyle(InsetFieldStyle())
                .autocorrectionDisabled()
                .disabled(result != nil)
                .onSubmit(checkMath)
            if result == nil {
                Button("Check", action: checkMath)
                    .buttonStyle(PrimaryButtonStyle(height: 44))
                    .fixedSize()
                    .disabled(answer.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
    }

    private func checkMath() {
        guard result == nil, let expected = problem.answer, !answer.isEmpty else { return }
        result = expected.matches(answer)
    }

    private var codeInput: some View {
        VStack(alignment: .leading, spacing: 12) {
            CodeEditor(text: $code, pythonReady: pythonReady)
                .frame(minHeight: 200)
                .disabled(result == true)
            if let r = runResult {
                Callout(kind: r.passed ? .success : .failure) {
                    VStack(alignment: .leading, spacing: 6) {
                        Label(r.passed ? "All tests passed" : "Tests failed",
                              systemImage: r.passed ? "checkmark.circle" : "xmark.circle")
                            .font(.system(size: 14, weight: .semibold))
                            .foregroundStyle(r.passed ? Theme.mint : Theme.accentText)
                        let detail = r.passed ? r.output : [r.output, r.error].filter { !$0.isEmpty }.joined(separator: "\n")
                        if !detail.isEmpty {
                            ScrollView(.horizontal) {
                                Text(detail)
                                    .font(Theme.mono(12))
                                    .foregroundStyle(r.passed ? Color(hex: 0x8FD9BD) : Theme.accentSoft)
                                    .textSelection(.enabled)
                            }
                        }
                    }
                }
            }
            HStack(spacing: 10) {
                Button {
                    Task { await runCode() }
                } label: {
                    if running { ProgressView().controlSize(.small).tint(.white) } else { Label("Run tests", systemImage: "play.fill") }
                }
                .buttonStyle(.primary)
                .disabled(running || result == true)
                if result == nil, runResult != nil {
                    Button("See solution") { result = false }
                        .buttonStyle(.secondary)
                }
            }
        }
    }

    private var pythonReady: Bool {
        if case .loading = PyodideRunner.shared.state { return false }
        return true
    }

    private func runCode() async {
        running = true
        defer { running = false }
        let r = await PyodideRunner.shared.run(code: code, tests: problem.tests)
        runResult = r
        if r.passed { result = true }
    }

    private var explanationInput: some View {
        VStack(alignment: .leading, spacing: 8) {
            DarkTextEditor(text: $answer, placeholder: "Your explanation…")
                .frame(minHeight: 140)
                .disabled(result != nil)
            if result == nil {
                if tutor.isConfigured {
                    Button {
                        Task { await gradeWithTutor() }
                    } label: {
                        if grading { ProgressView().controlSize(.small) } else { Text("Submit for feedback") }
                    }
                    .buttonStyle(.primary)
                    .disabled(answer.count < 20 || grading)
                } else {
                    RubricChecklist(rubric: problem.rubric ?? [], checks: $rubricChecks)
                    Button("Grade myself") {
                        result = rubricChecks.count == (problem.rubric ?? []).count
                    }
                    .buttonStyle(.primary)
                    .disabled(answer.count < 20)
                }
            }
            if let tutorFeedback {
                Callout(kind: .tutor) { MarkdownMathView(markdown: tutorFeedback) }
            }
        }
    }

    private func gradeWithTutor() async {
        grading = true
        defer { grading = false }
        do {
            let review = try await tutor.review(explanation: answer, prompt: problem.prompt,
                                                rubric: problem.rubric ?? [], topicTitle: topicTitle)
            tutorFeedback = review.feedback
            result = review.passed
        } catch {
            hintError = error.localizedDescription
            ErrorReporter.shared.report(error, area: "Tutor", context: ["step": "grade", "problem": problem.id], show: false)
        }
    }

    // MARK: Hints

    private var hintSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(hints.enumerated()), id: \.offset) { _, hint in
                Callout(kind: .tutor) {
                    HStack(alignment: .top, spacing: 10) {
                        Image(systemName: "lightbulb").foregroundStyle(Theme.accentSoft)
                        MarkdownMathView(markdown: hint)
                    }
                }
            }
            if let hintError {
                Text(hintError).font(.caption).foregroundStyle(Theme.accentText)
            }
            if result == nil && canHint {
                Button {
                    Task { await nextHint() }
                } label: {
                    if hintLoading { ProgressView().controlSize(.small) } else { Label(hints.isEmpty ? "Hint" : "Another hint", systemImage: "lightbulb") }
                }
                .buttonStyle(.pill)
                .disabled(hintLoading)
            }
        }
    }

    private var canHint: Bool {
        tutor.isConfigured || hints.count < (problem.hints?.count ?? 0)
    }

    private func nextHint() async {
        hintError = nil
        if tutor.isConfigured {
            hintLoading = true
            defer { hintLoading = false }
            do {
                let attempt = problem.kind == .code ? code : answer
                hints.append(try await tutor.hint(for: problem, topicTitle: topicTitle, attempt: attempt, previousHints: hints))
            } catch {
                hintError = error.localizedDescription
                ErrorReporter.shared.report(error, area: "Tutor", context: ["step": "hint", "problem": problem.id], show: false)
                appendStaticHint()
            }
        } else {
            appendStaticHint()
        }
    }

    private func appendStaticHint() {
        let offline = problem.hints ?? []
        let used = hints.filter { offline.contains($0) }.count
        if used < offline.count { hints.append(offline[used]) }
    }

    // MARK: Result

    private func resultBanner(_ correct: Bool) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Label(correct ? "Correct" : "Not quite", systemImage: correct ? "checkmark.circle.fill" : "xmark.circle.fill")
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(correct ? Theme.mint : Theme.accentText)
            if let solution = problem.solution {
                DisclosureGroup(correct ? "Compare with the worked solution" : "See the solution") {
                    MarkdownMathView(markdown: solution)
                }
                .tint(Theme.accentText)
                .foregroundStyle(Theme.body)
            } else if !correct, let expected = problem.answer?.value {
                Text("Expected: \(expected)").font(Theme.mono(15)).foregroundStyle(Theme.text)
            }
            Button("Continue") {
                let response = problem.kind == .code ? code : answer
                onFinish(ProblemOutcome(correct: correct, usedHint: !hints.isEmpty, response: response))
            }
            .buttonStyle(.primary)
            .keyboardShortcut(.defaultAction)
        }
        .card(fill: correct ? Theme.mintTint : Theme.accentTint,
              stroke: correct ? Theme.mintBorder : Theme.accentBorder, radius: 16)
    }
}

struct RubricChecklist: View {
    let rubric: [String]
    @Binding var checks: Set<Int>

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Check each point your explanation covers:").font(.caption).foregroundStyle(Theme.muted)
            ForEach(Array(rubric.enumerated()), id: \.offset) { i, item in
                Toggle(isOn: Binding(
                    get: { checks.contains(i) },
                    set: { if $0 { checks.insert(i) } else { checks.remove(i) } }
                )) {
                    Text(item).font(.subheadline).foregroundStyle(Theme.body)
                }
                .tint(Theme.accent)
                #if os(macOS)
                .toggleStyle(.checkbox)
                #endif
            }
        }
    }
}

/// Code editor panel: file header with Python status, line numbers, monospaced text.
/// TODO: syntax highlighting and Parsons-style scaffolds.
struct CodeEditor: View {
    @Binding var text: String
    var pythonReady = true

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("solution.py")
                    .font(Theme.mono(12))
                    .foregroundStyle(Theme.muted)
                Spacer()
                HStack(spacing: 6) {
                    Circle().fill(pythonReady ? Theme.mint : Theme.amber).frame(width: 6, height: 6)
                    Text(pythonReady ? "Python ready" : "Starting Python…")
                }
                .font(.system(size: 11))
                .foregroundStyle(pythonReady ? Theme.mint : Theme.amber)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(Theme.surface)
            Rectangle().fill(Theme.border).frame(height: 1)
            HStack(alignment: .top, spacing: 0) {
                let lines = max(text.split(separator: "\n", omittingEmptySubsequences: false).count, 1)
                Text((1...lines).map(String.init).joined(separator: "\n"))
                    .font(Theme.mono(14))
                    .foregroundStyle(Color(hex: 0x4A5064))
                    .multilineTextAlignment(.trailing)
                    .padding(.top, 8 + editorInset)
                    .padding(.horizontal, 10)
                    .accessibilityHidden(true)
                TextEditor(text: $text)
                    .font(Theme.mono(14))
                    .foregroundStyle(Theme.text)
                    .autocorrectionDisabled()
                    #if os(iOS)
                    .textInputAutocapitalization(.never)
                    #endif
                    .scrollContentBackground(.hidden)
                    .padding(.vertical, 8)
            }
        }
        .background(Theme.codeBg)
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).stroke(Theme.border, lineWidth: 1))
    }

    /// TextEditor's own top text inset, so line numbers line up with the text.
    private var editorInset: CGFloat {
        #if os(iOS)
        8
        #else
        0
        #endif
    }
}
