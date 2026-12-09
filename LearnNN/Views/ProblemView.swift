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
                .textFieldStyle(.roundedBorder)
                .font(.body.monospaced())
                .autocorrectionDisabled()
                .disabled(result != nil)
                .onSubmit(checkMath)
            if result == nil {
                Button("Check", action: checkMath)
                    .buttonStyle(.borderedProminent)
                    .disabled(answer.trimmingCharacters(in: .whitespaces).isEmpty)
            }
        }
    }

    private func checkMath() {
        guard result == nil, let expected = problem.answer, !answer.isEmpty else { return }
        result = expected.matches(answer)
    }

    private var codeInput: some View {
        VStack(alignment: .leading, spacing: 8) {
            CodeEditor(text: $code)
                .frame(minHeight: 180)
                .disabled(result == true)
            HStack {
                Button {
                    Task { await runCode() }
                } label: {
                    if running { ProgressView().controlSize(.small) } else { Label("Run tests", systemImage: "play.fill") }
                }
                .buttonStyle(.borderedProminent)
                .disabled(running || result == true)
                if case .loading = PyodideRunner.shared.state {
                    Text("Starting Python…").font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                if result == nil, runResult != nil {
                    Button("Give up and see solution") { result = false }
                        .font(.caption)
                }
            }
            if let r = runResult {
                ScrollView(.horizontal) {
                    Text(r.passed ? (r.output.isEmpty ? "All tests passed." : r.output + "\nAll tests passed.")
                                  : [r.output, r.error].filter { !$0.isEmpty }.joined(separator: "\n"))
                        .font(.caption.monospaced())
                        .foregroundStyle(r.passed ? .green : .red)
                        .textSelection(.enabled)
                        .padding(8)
                }
                .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 8))
            }
        }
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
            TextEditor(text: $answer)
                .frame(minHeight: 140)
                .padding(4)
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(.quaternary))
                .disabled(result != nil)
            if result == nil {
                if tutor.isConfigured {
                    Button {
                        Task { await gradeWithTutor() }
                    } label: {
                        if grading { ProgressView().controlSize(.small) } else { Text("Submit for feedback") }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(answer.count < 20 || grading)
                } else {
                    RubricChecklist(rubric: problem.rubric ?? [], checks: $rubricChecks)
                    Button("Grade myself") {
                        result = rubricChecks.count == (problem.rubric ?? []).count
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(answer.count < 20)
                }
            }
            if let tutorFeedback {
                MarkdownMathView(markdown: tutorFeedback)
                    .padding(8)
                    .background(.blue.opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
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
        }
    }

    // MARK: Hints

    private var hintSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(hints.enumerated()), id: \.offset) { _, hint in
                HStack(alignment: .top) {
                    Image(systemName: "lightbulb").foregroundStyle(.yellow)
                    MarkdownMathView(markdown: hint)
                }
            }
            if let hintError {
                Text(hintError).font(.caption).foregroundStyle(.red)
            }
            if result == nil && canHint {
                Button {
                    Task { await nextHint() }
                } label: {
                    if hintLoading { ProgressView().controlSize(.small) } else { Label(hints.isEmpty ? "Hint" : "Another hint", systemImage: "lightbulb") }
                }
                .buttonStyle(.bordered)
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
                .font(.headline)
                .foregroundStyle(correct ? .green : .red)
            if let solution = problem.solution {
                DisclosureGroup(correct ? "Compare with the worked solution" : "See the solution") {
                    MarkdownMathView(markdown: solution)
                }
            } else if !correct, let expected = problem.answer?.value {
                Text("Expected: \(expected)").font(.body.monospaced())
            }
            Button("Continue") {
                let response = problem.kind == .code ? code : answer
                onFinish(ProblemOutcome(correct: correct, usedHint: !hints.isEmpty, response: response))
            }
            .buttonStyle(.borderedProminent)
            .keyboardShortcut(.defaultAction)
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background((correct ? Color.green : Color.red).opacity(0.08), in: RoundedRectangle(cornerRadius: 12))
    }
}

struct RubricChecklist: View {
    let rubric: [String]
    @Binding var checks: Set<Int>

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Check each point your explanation covers:").font(.caption).foregroundStyle(.secondary)
            ForEach(Array(rubric.enumerated()), id: \.offset) { i, item in
                Toggle(isOn: Binding(
                    get: { checks.contains(i) },
                    set: { if $0 { checks.insert(i) } else { checks.remove(i) } }
                )) {
                    Text(item).font(.subheadline)
                }
                #if os(macOS)
                .toggleStyle(.checkbox)
                #endif
            }
        }
    }
}

/// Plain monospaced editor. TODO: syntax highlighting and Parsons-style scaffolds.
struct CodeEditor: View {
    @Binding var text: String

    var body: some View {
        TextEditor(text: $text)
            .font(.system(.callout, design: .monospaced))
            .autocorrectionDisabled()
            #if os(iOS)
            .textInputAutocapitalization(.never)
            #endif
            .scrollContentBackground(.hidden)
            .padding(6)
            .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 8))
    }
}
