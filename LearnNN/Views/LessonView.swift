import SwiftUI
import SwiftData

/// The lesson loop from the research:
/// intro -> worked example -> faded example -> concept practice to a streak -> coding drills
/// -> typed self-explanation -> done (topic mastered, FSRS review card created).
/// "Concepts only" stops after concept practice; the drills then wait in the Code gym.
struct LessonView: View {
    let topic: Topic
    let lesson: Lesson

    enum Phase: Int, CaseIterable {
        case intro, worked, faded, practice, drills, explain, done
        var title: String {
            switch self {
            case .intro: "Intro"
            case .worked: "Worked example"
            case .faded: "Your turn, with help"
            case .practice: "Check the idea"
            case .drills: "Coding drills"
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
    @State private var conceptOnly = false
    @State private var drillQueue: [Problem] = []
    @State private var drillIndex = 0
    @State private var drillMissed: [Problem] = []
    @State private var drillsFirstTryRight = 0
    @State private var drillRound = 1
    @State private var practiceIndex = 0
    @State private var streak = 0
    @State private var practiceAttempts = 0
    @State private var hintsUsedInPractice = 0
    @State private var explanation = ""
    @State private var explanationFeedback: String?
    @State private var rubricChecks: Set<Int> = []
    @State private var submitting = false
    @State private var errorText: String?

    /// Concept checks are short, so a streak of 3 shows the idea landed; the drills come after.
    private var masteryStreak: Int { min(3, max(lesson.conceptProblems.count, 1)) }

    private var visiblePhases: [Phase] {
        var phases = Phase.allCases.filter { $0 != .drills || !lesson.drills.isEmpty }
        if conceptOnly { phases.removeAll { $0 == .drills || $0 == .explain } }
        return phases
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                PhaseBar(phases: visiblePhases, current: phase)
                Eyebrow(phase.title)
                switch phase {
                case .intro: intro
                case .worked: worked
                case .faded: faded
                case .practice: practice
                case .drills: drills
                case .explain: explain
                case .done: done
                }
            }
            .padding(20)
            .frame(maxWidth: 760, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .scrollDismissesKeyboard(.interactively)
        .screenBackground()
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
            if let resources = lesson.resources, !resources.isEmpty {
                ResourceList(resources: resources)
            }
            Button("Start the full lesson") { conceptOnly = false; phase = .worked }.buttonStyle(.primary)
            if !lesson.drills.isEmpty {
                Button("Concepts only (no coding)") { conceptOnly = true; phase = .worked }.buttonStyle(.secondary)
                Text("Concepts only skips the \(lesson.drills.count) coding drills. They wait for you in the Code gym, and the topic counts as mastered once you've solved them.")
                    .font(.footnote).foregroundStyle(Theme.muted)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var worked: some View {
        VStack(alignment: .leading, spacing: 14) {
            LessonTitle(lesson.workedExample.title)
            MarkdownMathView(markdown: lesson.workedExample.problem)
            ForEach(0..<min(revealedSteps, lesson.workedExample.steps.count), id: \.self) { i in
                StepCard(number: i + 1, highlighted: i == revealedSteps - 1) { MarkdownMathView(markdown: lesson.workedExample.steps[i]) }
            }
            if revealedSteps < lesson.workedExample.steps.count {
                Button("Next step") { withAnimation(.snappy) { revealedSteps += 1 } }.buttonStyle(.secondary)
            } else {
                Button("I follow it, continue") { phase = .faded }.buttonStyle(.primary)
            }
        }
    }

    private var faded: some View {
        let steps = lesson.fadedExample.steps
        return VStack(alignment: .leading, spacing: 14) {
            LessonTitle(lesson.fadedExample.title)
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
                                .textFieldStyle(InsetFieldStyle())
                                .autocorrectionDisabled()
                                .disabled(fadedChecked)
                                if fadedChecked {
                                    let ok = blank.matches(fadedAnswers[i] ?? "")
                                    Image(systemName: ok ? "checkmark.circle.fill" : "xmark.circle.fill")
                                        .foregroundStyle(ok ? Theme.mint : Theme.accentText)
                                }
                            }
                            if fadedChecked && !blank.matches(fadedAnswers[i] ?? "") {
                                Text("Expected: \(blank.value)").font(Theme.mono(12)).foregroundStyle(Theme.muted)
                            }
                        }
                    }
                }
            }
            if fadedChecked {
                Button("Continue to practice") { phase = .practice }.buttonStyle(.primary)
            } else {
                Button("Check") { fadedChecked = true }.buttonStyle(.primary)
            }
        }
    }

    private var practice: some View {
        let problems = lesson.conceptProblems
        return VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("Get \(masteryStreak) right in a row to move on.")
                    .foregroundStyle(Theme.body)
                Spacer()
                HStack(spacing: 4) {
                    ForEach(0..<masteryStreak, id: \.self) { i in
                        Circle().fill(i < streak ? Theme.mint : Theme.track).frame(width: 10, height: 10)
                    }
                }
                .accessibilityElement(children: .ignore)
                .accessibilityLabel("Streak \(streak) of \(masteryStreak)")
            }
            .font(.subheadline)
            if !problems.isEmpty {
                let problem = problems[practiceIndex % problems.count]
                ProblemView(problem: problem, topicTitle: topic.title) { outcome in
                    record(problem, outcome, context: "lesson")
                    practiceAttempts += 1
                    if outcome.usedHint { hintsUsedInPractice += 1 }
                    streak = outcome.correct ? streak + 1 : 0
                    if streak >= masteryStreak {
                        afterConceptPractice()
                    } else {
                        practiceIndex += 1
                    }
                }
                .id("\(problem.id)-\(practiceAttempts)")
            } else {
                Button("Continue") { afterConceptPractice() }.buttonStyle(.primary)
            }
        }
    }

    private func afterConceptPractice() {
        if conceptOnly {
            finishConcept()
        } else if !lesson.drills.isEmpty {
            drillQueue = lesson.drills
            drillIndex = 0
            drillMissed = []
            phase = .drills
        } else {
            phase = .explain
        }
    }

    /// Every drill once, easy to hard. Missed ones can be retried at the end.
    private var drills: some View {
        VStack(alignment: .leading, spacing: 14) {
            if drillIndex < drillQueue.count {
                let problem = drillQueue[drillIndex]
                HStack {
                    Text(drillRound == 1 ? "Drill \(drillIndex + 1) of \(drillQueue.count)" : "Retry \(drillIndex + 1) of \(drillQueue.count)")
                        .font(Theme.mono(12)).foregroundStyle(Theme.muted)
                    Spacer()
                    ProgressView(value: Double(drillIndex), total: Double(drillQueue.count))
                        .tint(Theme.mint).frame(width: 120)
                }
                ProblemView(problem: problem, topicTitle: topic.title) { outcome in
                    record(problem, outcome, context: "lesson")
                    practiceAttempts += 1
                    if outcome.usedHint { hintsUsedInPractice += 1 }
                    if outcome.correct && !outcome.usedHint {
                        if drillRound == 1 { drillsFirstTryRight += 1 }
                    } else {
                        drillMissed.append(problem)
                    }
                    drillIndex += 1
                }
                .id("\(problem.id)-\(practiceAttempts)")
            } else {
                Label(drillRound == 1 ? "\(drillsFirstTryRight) of \(drillQueue.count) drills right first time, no hints"
                                      : "Retry round done",
                      systemImage: "dumbbell.fill")
                    .font(Theme.display(18, .semibold)).foregroundStyle(Theme.mint)
                if !drillMissed.isEmpty {
                    Text("\(drillMissed.count) drill\(drillMissed.count == 1 ? "" : "s") needed another look. A second try now makes them stick; the Code gym will also bring them back.")
                        .foregroundStyle(Theme.body)
                        .fixedSize(horizontal: false, vertical: true)
                    Button("Retry the \(drillMissed.count) I missed") {
                        drillQueue = drillMissed
                        drillMissed = []
                        drillIndex = 0
                        drillRound += 1
                    }
                    .buttonStyle(.secondary)
                }
                Button("Continue") { phase = .explain }.buttonStyle(.primary)
            }
        }
    }

    private var explain: some View {
        let tutor = ClaudeTutor()
        return VStack(alignment: .leading, spacing: 14) {
            MarkdownMathView(markdown: lesson.selfExplanation.prompt)
            DarkTextEditor(text: $explanation, placeholder: "Explain it like you'd teach it…")
                .frame(minHeight: 160)
            if let explanationFeedback {
                Callout(kind: .tutor) { MarkdownMathView(markdown: explanationFeedback) }
            }
            if let errorText { Text(errorText).font(.caption).foregroundStyle(Theme.accentText) }
            if tutor.isConfigured {
                HStack {
                    Button {
                        Task { await submitExplanation(tutor) }
                    } label: {
                        if submitting { ProgressView().controlSize(.small) } else { Text(explanationFeedback == nil ? "Get feedback" : "Resubmit") }
                    }
                    .buttonStyle(.primary)
                    .disabled(explanation.count < 40 || submitting)
                    if explanationFeedback != nil {
                        Button("Finish lesson") { finish(feedback: explanationFeedback ?? "") }.buttonStyle(.secondary)
                    }
                }
            } else {
                RubricChecklist(rubric: lesson.selfExplanation.rubric, checks: $rubricChecks)
                Button("Finish lesson") { finish(feedback: "Self-checked \(rubricChecks.count)/\(lesson.selfExplanation.rubric.count) rubric points") }
                    .buttonStyle(.primary)
                    .disabled(explanation.count < 40)
            }
        }
    }

    @ViewBuilder
    private var done: some View {
        if conceptOnly {
            VStack(alignment: .leading, spacing: 12) {
                Label("Concept done", systemImage: "lightbulb.fill")
                    .font(Theme.display(20, .semibold))
                    .foregroundStyle(Theme.mint)
                Text("\(lesson.drills.count) coding drills for \(topic.title) are waiting in the Code gym (Practice tab). Solve them and the topic is mastered.")
                    .foregroundStyle(Theme.body)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .card(fill: Theme.mintTint, stroke: Theme.mintBorder)
        } else {
            masteredCard
        }
    }

    private var masteredCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("\(topic.title) mastered", systemImage: "checkmark.seal.fill")
                .font(Theme.display(20, .semibold))
                .foregroundStyle(Theme.mint)
            Text("It's now in your review queue. The first review comes back in a few days, then at growing intervals.")
                .foregroundStyle(Theme.body)
            Text("Practice: \(practiceAttempts) problems, \(hintsUsedInPractice) with hints.")
                .font(Theme.mono(13))
                .foregroundStyle(Theme.muted)
        }
        .card(fill: Theme.mintTint, stroke: Theme.mintBorder)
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

    private func finishConcept() {
        let p = progressRecord
        if p.conceptDoneAt == nil { p.conceptDoneAt = .now }
        if p.status != .mastered { p.status = .inProgress }
        try? context.save()
        phase = .done
    }

    private func finish(feedback: String) {
        context.insert(SelfExplanation(topicID: topic.id, text: explanation, feedback: feedback))
        let p = progressRecord
        p.status = .mastered
        p.masteredAt = .now
        if p.conceptDoneAt == nil { p.conceptDoneAt = .now }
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
    let phases: [LessonView.Phase]
    let current: LessonView.Phase
    var body: some View {
        HStack(spacing: 6) {
            ForEach(phases, id: \.self) { p in
                Capsule()
                    .fill(p.rawValue < current.rawValue ? Theme.mint : (p == current ? Theme.accent : Theme.track))
                    .frame(height: 4)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Step \((phases.firstIndex(of: current) ?? 0) + 1) of \(phases.count): \(current.title)")
    }
}

/// "Go deeper" links: the matching book chapter, video or problem set.
private struct ResourceList: View {
    let resources: [ResourceLink]
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Eyebrow("Go deeper")
            ForEach(resources, id: \.self) { r in
                if let url = URL(string: r.url) {
                    Link(destination: url) {
                        HStack(alignment: .top, spacing: 12) {
                            Image(systemName: icon(r.kind))
                                .font(.system(size: 14, weight: .semibold))
                                .foregroundStyle(Theme.accentText)
                                .frame(width: 22, height: 22)
                            VStack(alignment: .leading, spacing: 3) {
                                Text(r.title)
                                    .font(.system(size: 15, weight: .medium))
                                    .foregroundStyle(Theme.text)
                                    .multilineTextAlignment(.leading)
                                    .fixedSize(horizontal: false, vertical: true)
                                if let note = r.note {
                                    Text(note).font(.system(size: 13)).foregroundStyle(Theme.muted)
                                        .multilineTextAlignment(.leading)
                                        .fixedSize(horizontal: false, vertical: true)
                                }
                            }
                            Spacer(minLength: 0)
                            Image(systemName: "arrow.up.right").font(.system(size: 12)).foregroundStyle(Theme.faint)
                        }
                        .card(fill: Theme.surface, stroke: Theme.border, radius: 14, padding: 12)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("\(label(r.kind)): \(r.title)")
                }
            }
        }
    }

    private func icon(_ kind: String?) -> String {
        switch kind {
        case "watch": "play.rectangle.fill"
        case "practice": "pencil.and.list.clipboard"
        default: "book.fill"
        }
    }

    private func label(_ kind: String?) -> String {
        switch kind {
        case "watch": "Watch"
        case "practice": "Practice"
        default: "Read"
        }
    }
}

private struct LessonTitle: View {
    let text: String
    init(_ text: String) { self.text = text }
    var body: some View {
        Text(text)
            .font(Theme.display(26, .semibold))
            .tracking(-0.3)
            .foregroundStyle(Theme.text)
            .fixedSize(horizontal: false, vertical: true)
    }
}

struct StepCard<Content: View>: View {
    let number: Int
    var highlighted: Bool = false
    @ViewBuilder var content: Content
    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Text("\(number)")
                .font(Theme.mono(13, .semibold))
                .foregroundStyle(highlighted ? .white : Theme.mint)
                .frame(width: 26, height: 26)
                .background(highlighted ? Theme.accent : Theme.mintTint, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            content
        }
        .card(fill: highlighted ? Theme.accentTint : Theme.surface,
              stroke: highlighted ? Theme.accentBorder : Theme.border,
              radius: 16, padding: 14)
    }
}

/// Multi-line editor on a dark inset with a placeholder.
struct DarkTextEditor: View {
    @Binding var text: String
    var placeholder: String = ""
    var monospaced = false

    var body: some View {
        ZStack(alignment: .topLeading) {
            if text.isEmpty {
                Text(placeholder)
                    .foregroundStyle(Theme.faint)
                    .padding(.horizontal, 13)
                    .padding(.vertical, 16)
                    .allowsHitTesting(false)
            }
            TextEditor(text: $text)
                .font(monospaced ? Theme.mono(14) : .system(size: 16))
                .foregroundStyle(Theme.text)
                .scrollContentBackground(.hidden)
                .padding(8)
        }
        .background(Theme.codeBg, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(Theme.border, lineWidth: 1))
    }
}
