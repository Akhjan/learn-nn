import SwiftUI
import SwiftData

/// The lesson loop from the research:
/// intro -> worked example -> faded example -> practice to mastery -> typed self-explanation -> done
/// (topic mastered, FSRS review card created).
struct LessonView: View {
    let topic: Topic
    let lesson: Lesson

    enum Phase: Int, CaseIterable {
        case intro, worked, faded, practice, explain, done
        var title: String {
            switch self {
            case .intro: "Intro"
            case .worked: "Worked example"
            case .faded: "Your turn, with help"
            case .practice: "Practice"
            case .explain: "Explain it"
            case .done: "Done"
            }
        }
    }

    @Environment(\.modelContext) private var context
    @Query private var allProgress: [TopicProgress]
    @Query private var cards: [ReviewCard]

    @State private var phase: Phase = .intro
    @State private var revealedSteps = 1
    @State private var fadedAnswers: [Int: String] = [:]
    @State private var fadedChecked = false
    @State private var practiceIndex = 0
    @State private var streak = 0
    @State private var practiceAttempts = 0
    @State private var hintsUsedInPractice = 0
    @State private var explanation = ""
    @State private var explanationFeedback: String?
    @State private var rubricChecks: Set<Int> = []
    @State private var submitting = false
    @State private var errorText: String?

    private var masteryStreak: Int { min(lesson.masteryStreak ?? 3, max(lesson.practice.count, 1)) }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                PhaseBar(current: phase)
                Text(phase.title).font(.title2.bold())
                switch phase {
                case .intro: intro
                case .worked: worked
                case .faded: faded
                case .practice: practice
                case .explain: explain
                case .done: done
                }
            }
            .padding()
            .frame(maxWidth: 760, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .navigationTitle(topic.title)
        #if os(iOS)
        .navigationBarTitleDisplayMode(.inline)
        #endif
        .onAppear(perform: markStarted)
    }

    // MARK: Phases

    private var intro: some View {
        VStack(alignment: .leading, spacing: 16) {
            MarkdownMathView(markdown: lesson.intro)
            Button("Start") { phase = .worked }.buttonStyle(.borderedProminent)
        }
    }

    private var worked: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(lesson.workedExample.title).font(.headline)
            MarkdownMathView(markdown: lesson.workedExample.problem)
            ForEach(0..<min(revealedSteps, lesson.workedExample.steps.count), id: \.self) { i in
                StepCard(number: i + 1) { MarkdownMathView(markdown: lesson.workedExample.steps[i]) }
            }
            if revealedSteps < lesson.workedExample.steps.count {
                Button("Next step") { revealedSteps += 1 }.buttonStyle(.bordered)
            } else {
                Button("I follow it, continue") { phase = .faded }.buttonStyle(.borderedProminent)
            }
        }
    }

    private var faded: some View {
        let steps = lesson.fadedExample.steps
        return VStack(alignment: .leading, spacing: 14) {
            Text(lesson.fadedExample.title).font(.headline)
            MarkdownMathView(markdown: lesson.fadedExample.problem)
            ForEach(Array(steps.enumerated()), id: \.offset) { i, step in
                StepCard(number: i + 1) {
                    VStack(alignment: .leading, spacing: 8) {
                        MarkdownMathView(markdown: step.text)
                        if let blank = step.blank {
                            HStack {
                                TextField("Fill in this step", text: Binding(
                                    get: { fadedAnswers[i] ?? "" },
                                    set: { fadedAnswers[i] = $0 }
                                ))
                                .textFieldStyle(.roundedBorder)
                                .font(.body.monospaced())
                                .autocorrectionDisabled()
                                .disabled(fadedChecked)
                                if fadedChecked {
                                    let ok = blank.matches(fadedAnswers[i] ?? "")
                                    Image(systemName: ok ? "checkmark.circle.fill" : "xmark.circle.fill")
                                        .foregroundStyle(ok ? .green : .red)
                                }
                            }
                            if fadedChecked && !blank.matches(fadedAnswers[i] ?? "") {
                                Text("Expected: \(blank.value)").font(.caption.monospaced()).foregroundStyle(.secondary)
                            }
                        }
                    }
                }
            }
            if fadedChecked {
                Button("Continue to practice") { phase = .practice }.buttonStyle(.borderedProminent)
            } else {
                Button("Check") { fadedChecked = true }.buttonStyle(.borderedProminent)
            }
        }
    }

    private var practice: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Get \(masteryStreak) right in a row to master this.")
                Spacer()
                HStack(spacing: 4) {
                    ForEach(0..<masteryStreak, id: \.self) { i in
                        Image(systemName: i < streak ? "circle.fill" : "circle").foregroundStyle(.tint)
                    }
                }
            }
            .font(.subheadline)
            if !lesson.practice.isEmpty {
                let problem = lesson.practice[practiceIndex % lesson.practice.count]
                ProblemView(problem: problem, topicTitle: topic.title) { outcome in
                    record(problem, outcome, context: "lesson")
                    practiceAttempts += 1
                    if outcome.usedHint { hintsUsedInPractice += 1 }
                    streak = outcome.correct ? streak + 1 : 0
                    if streak >= masteryStreak {
                        phase = .explain
                    } else {
                        practiceIndex += 1
                    }
                }
                .id("\(problem.id)-\(practiceAttempts)")
            } else {
                Button("Continue") { phase = .explain }
            }
        }
    }

    private var explain: some View {
        let tutor = ClaudeTutor()
        return VStack(alignment: .leading, spacing: 14) {
            MarkdownMathView(markdown: lesson.selfExplanation.prompt)
            TextEditor(text: $explanation)
                .frame(minHeight: 160)
                .padding(4)
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(.quaternary))
            if let explanationFeedback {
                MarkdownMathView(markdown: explanationFeedback)
                    .padding(8)
                    .background(.blue.opacity(0.08), in: RoundedRectangle(cornerRadius: 8))
            }
            if let errorText { Text(errorText).font(.caption).foregroundStyle(.red) }
            if tutor.isConfigured {
                HStack {
                    Button {
                        Task { await submitExplanation(tutor) }
                    } label: {
                        if submitting { ProgressView().controlSize(.small) } else { Text(explanationFeedback == nil ? "Get feedback" : "Resubmit") }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(explanation.count < 40 || submitting)
                    if explanationFeedback != nil {
                        Button("Finish lesson") { finish(feedback: explanationFeedback ?? "") }.buttonStyle(.bordered)
                    }
                }
            } else {
                RubricChecklist(rubric: lesson.selfExplanation.rubric, checks: $rubricChecks)
                Button("Finish lesson") { finish(feedback: "Self-checked \(rubricChecks.count)/\(lesson.selfExplanation.rubric.count) rubric points") }
                    .buttonStyle(.borderedProminent)
                    .disabled(explanation.count < 40)
            }
        }
    }

    private var done: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("\(topic.title) mastered", systemImage: "checkmark.seal.fill").font(.title3).foregroundStyle(.green)
            Text("It's now in your review queue. The first review comes back in a few days, then at growing intervals.")
            Text("Practice: \(practiceAttempts) problems, \(hintsUsedInPractice) with hints.").foregroundStyle(.secondary)
        }
    }

    // MARK: Persistence

    private var progressRecord: TopicProgress {
        if let p = allProgress.first(where: { $0.topicID == topic.id }) { return p }
        let p = TopicProgress(topicID: topic.id)
        context.insert(p)
        return p
    }

    private func markStarted() {
        let p = progressRecord
        if p.status != .mastered {
            p.status = .inProgress
            if p.startedAt == nil { p.startedAt = .now }
        }
    }

    private func record(_ problem: Problem, _ outcome: ProblemOutcome, context ctx: String) {
        context.insert(AttemptLog(problemID: problem.id, topicID: topic.id, context: ctx,
                                  correct: outcome.correct, usedHint: outcome.usedHint, response: outcome.response))
    }

    private func submitExplanation(_ tutor: ClaudeTutor) async {
        submitting = true
        errorText = nil
        defer { submitting = false }
        do {
            let review = try await tutor.review(explanation: explanation, prompt: lesson.selfExplanation.prompt,
                                                rubric: lesson.selfExplanation.rubric, topicTitle: topic.title)
            explanationFeedback = (review.passed ? "**Solid.** " : "**Worth another pass.** ") + review.feedback
        } catch {
            errorText = error.localizedDescription
        }
    }

    private func finish(feedback: String) {
        context.insert(SelfExplanation(topicID: topic.id, text: explanation, feedback: feedback))
        let p = progressRecord
        p.status = .mastered
        p.masteredAt = .now
        if !cards.contains(where: { $0.topicID == topic.id }) {
            let card = ReviewCard(topicID: topic.id)
            let rating: FSRS.Rating = hintsUsedInPractice == 0 && practiceAttempts <= masteryStreak ? .easy : .good
            card.apply(FSRS(desiredRetention: SettingsKeys.desiredRetention).schedule(card.memoryState, rating: rating))
            context.insert(card)
        }
        try? context.save()
        phase = .done
    }
}

private struct PhaseBar: View {
    let current: LessonView.Phase
    var body: some View {
        HStack(spacing: 4) {
            ForEach(LessonView.Phase.allCases, id: \.self) { p in
                Capsule()
                    .fill(p.rawValue <= current.rawValue ? Color.accentColor : Color.secondary.opacity(0.25))
                    .frame(height: 4)
            }
        }
    }
}

struct StepCard<Content: View>: View {
    let number: Int
    @ViewBuilder var content: Content
    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Text("\(number)")
                .font(.caption.bold())
                .frame(width: 22, height: 22)
                .background(Circle().fill(Color.accentColor.opacity(0.15)))
            content
        }
    }
}
