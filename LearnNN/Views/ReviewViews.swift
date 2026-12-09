import SwiftUI
import SwiftData

struct ReviewHomeView: View {
    @Query(sort: \ReviewCard.due) private var cards: [ReviewCard]
    @Environment(ContentStore.self) private var content

    var body: some View {
        let due = cards.filter { $0.due <= .now }
        List {
            Section {
                if due.isEmpty {
                    Text("Nothing due. Nice.").foregroundStyle(.secondary)
                } else {
                    NavigationLink { ReviewSessionView() } label: {
                        Label("Start review (\(due.count))", systemImage: "play.fill")
                    }
                }
            }
            Section("Upcoming") {
                ForEach(cards.filter { $0.due > .now }) { card in
                    HStack {
                        Text(content.topic(card.topicID)?.title ?? card.topicID)
                        Spacer()
                        Text(card.due, format: .relative(presentation: .named))
                            .foregroundStyle(.secondary).font(.caption)
                    }
                }
            }
        }
        .navigationTitle("Review")
    }
}

/// Interleaved review: a fresh problem per due topic, graded automatically,
/// rescheduled with FSRS.
struct ReviewSessionView: View {
    @Environment(\.modelContext) private var context
    @Environment(ContentStore.self) private var content
    @Query private var cards: [ReviewCard]

    @State private var queue: [ReviewItem] = []
    @State private var index = 0
    @State private var built = false
    @State private var correctCount = 0

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if !built {
                    ProgressView()
                } else if index < queue.count {
                    let item = queue[index]
                    HStack {
                        Text(item.topic.title).font(.caption).padding(.horizontal, 8).padding(.vertical, 3)
                            .background(Capsule().fill(Color.accentColor.opacity(0.15)))
                        Spacer()
                        Text("\(index + 1) of \(queue.count)").font(.caption).foregroundStyle(.secondary)
                    }
                    ProblemView(problem: item.problem, topicTitle: item.topic.title) { outcome in
                        grade(item, outcome)
                    }
                    .id(item.id)
                } else {
                    Label("Review done: \(correctCount) of \(queue.count) right", systemImage: "checkmark.seal.fill")
                        .font(.title3).foregroundStyle(.green)
                    Text("Missed topics come back tomorrow; the rest are spaced further out.")
                        .foregroundStyle(.secondary)
                }
            }
            .padding()
            .frame(maxWidth: 760, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .navigationTitle("Review")
        .onAppear {
            guard !built else { return }
            queue = ReviewQueue.build(cards: cards, content: content)
            built = true
        }
    }

    private func grade(_ item: ReviewItem, _ outcome: ProblemOutcome) {
        context.insert(AttemptLog(problemID: item.problem.id, topicID: item.topic.id, context: "review",
                                  correct: outcome.correct, usedHint: outcome.usedHint, response: outcome.response))
        let rating = FSRS.Rating.from(correct: outcome.correct, usedHint: outcome.usedHint)
        let scheduler = FSRS(desiredRetention: SettingsKeys.desiredRetention)
        item.card.apply(scheduler.schedule(item.card.memoryState, rating: rating))
        if outcome.correct { correctCount += 1 }
        try? context.save()
        index += 1
    }
}
