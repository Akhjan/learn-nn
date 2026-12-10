import SwiftUI
import SwiftData

/// Code gym: coding drills only, no reading. Pick one topic or a mixed set across every
/// unlocked topic. Drills you've never solved, or last got wrong or needed hints for,
/// come up first.
struct CodeGymView: View {
    @Environment(ContentStore.self) private var content
    @Query private var progress: [TopicProgress]
    @Query private var attempts: [AttemptLog]

    var body: some View {
        let progressMap = progress.byTopic
        let stats = DrillStats(attempts: attempts)
        let topics = GymTopics.open(content: content, progress: progressMap)
        let totalOpen = topics.reduce(0) { $0 + $1.drills.count }
        let totalSolved = topics.reduce(0) { $0 + $1.drills.filter { stats.solved($0.id) }.count }

        List {
            Section {
                if topics.isEmpty {
                    Text("Unlock a topic on the Map to get its drills here.").foregroundStyle(Theme.muted)
                } else {
                    NavigationLink { GymSessionView(topicID: nil) } label: {
                        VStack(alignment: .leading, spacing: 4) {
                            Label("Mixed drills (10)", systemImage: "shuffle")
                                .foregroundStyle(Theme.accentText)
                            Text("From every topic you've unlocked. Mixing makes you pick the right tool, which is what makes it stick.")
                                .font(.caption).foregroundStyle(Theme.muted)
                        }
                    }
                }
            } footer: {
                if !topics.isEmpty {
                    Text("\(totalSolved) of \(totalOpen) drills solved")
                }
            }
            .listRowBackground(Theme.surface)

            Section("By topic") {
                ForEach(topics, id: \.topic.id) { item in
                    let solved = item.drills.filter { stats.solved($0.id) }.count
                    let waiting = progressMap[item.topic.id].map { $0.conceptDoneAt != nil && $0.status != .mastered } ?? false
                    NavigationLink { GymSessionView(topicID: item.topic.id) } label: {
                        HStack {
                            VStack(alignment: .leading, spacing: 3) {
                                Text(item.topic.title).foregroundStyle(Theme.text)
                                if waiting {
                                    Text("Concept done: solve the lesson's drills to master it")
                                        .font(.caption).foregroundStyle(Theme.amber)
                                }
                            }
                            Spacer()
                            Text("\(solved)/\(item.drills.count)")
                                .font(Theme.mono(13))
                                .foregroundStyle(solved == item.drills.count ? Theme.mint : Theme.muted)
                        }
                    }
                }
            }
            .listRowBackground(Theme.surface)
        }
        .themedList()
        .navigationTitle("Code gym")
    }
}

/// Unlocked topics that have coding drills, in curriculum order.
enum GymTopics {
    struct Item { let topic: Topic; let lesson: Lesson; let drills: [Problem] }

    static func open(content: ContentStore, progress: [String: TopicProgress]) -> [Item] {
        content.curriculum.topics.compactMap { topic in
            guard content.status(of: topic, progress: progress) != .locked,
                  let lesson = content.lessons[topic.id], !lesson.gymDrills.isEmpty else { return nil }
            return Item(topic: topic, lesson: lesson, drills: lesson.gymDrills)
        }
    }
}

/// What the attempt log says about each drill.
struct DrillStats {
    private var everSolved: Set<String> = []
    private var last: [String: AttemptLog] = [:]

    init(attempts: [AttemptLog]) {
        for a in attempts {
            if a.correct { everSolved.insert(a.problemID) }
            if let prev = last[a.problemID], prev.date >= a.date { continue }
            last[a.problemID] = a
        }
    }

    func solved(_ id: String) -> Bool { everSolved.contains(id) }

    /// Higher comes first: never solved, then last try wrong or hinted, then the least recently seen.
    func priority(_ id: String, now: Date = .now) -> Double {
        guard let l = last[id] else { return 3 }
        if !everSolved.contains(id) { return 2.5 }
        if !l.correct || l.usedHint { return 2 }
        let days = now.timeIntervalSince(l.date) / 86_400
        return min(1.5, days / 14)
    }
}

/// Marks a topic mastered once its concept is done and every lesson drill has been solved.
enum GymMastery {
    @discardableResult
    static func check(topicID: String, content: ContentStore, progress: [TopicProgress],
                      attempts: [AttemptLog], justSolved: String?, cards: [ReviewCard], context: ModelContext) -> Bool {
        guard let p = progress.first(where: { $0.topicID == topicID }),
              p.conceptDoneAt != nil, p.status != .mastered,
              let lesson = content.lessons[topicID] else { return false }
        let stats = DrillStats(attempts: attempts)
        guard lesson.drills.allSatisfy({ stats.solved($0.id) || $0.id == justSolved }) else { return false }
        p.status = .mastered
        p.masteredAt = .now
        if !cards.contains(where: { $0.topicID == topicID }) {
            let card = ReviewCard(topicID: topicID)
            card.apply(FSRS(desiredRetention: SettingsKeys.desiredRetention).schedule(card.memoryState, rating: .good))
            context.insert(card)
        }
        return true
    }
}

struct GymSessionView: View {
    /// nil = mixed across every unlocked topic.
    let topicID: String?
    var length = 10

    @Environment(\.modelContext) private var context
    @Environment(ContentStore.self) private var content
    @Query private var progress: [TopicProgress]
    @Query private var attempts: [AttemptLog]
    @Query private var cards: [ReviewCard]

    @State private var queue: [(topic: Topic, problem: Problem)] = []
    @State private var index = 0
    @State private var built = false
    @State private var rightCount = 0
    @State private var newlyMastered: [String] = []

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if !built {
                    ProgressView()
                } else if queue.isEmpty {
                    Text("No drills here yet.").foregroundStyle(Theme.muted)
                } else if index < queue.count {
                    let item = queue[index]
                    HStack {
                        Text(item.topic.title).font(.caption.weight(.semibold)).foregroundStyle(Theme.accentSoft)
                            .padding(.horizontal, 10).padding(.vertical, 4)
                            .background(Capsule().fill(Theme.accentTintStrong))
                        Spacer()
                        Text("\(index + 1) of \(queue.count)").font(Theme.mono(12)).foregroundStyle(Theme.muted)
                    }
                    ProblemView(problem: item.problem, topicTitle: item.topic.title) { outcome in
                        grade(item.topic, item.problem, outcome)
                    }
                    .id("\(item.problem.id)-\(index)")
                } else {
                    Label("\(rightCount) of \(queue.count) right", systemImage: "dumbbell.fill")
                        .font(Theme.display(20, .semibold)).foregroundStyle(Theme.mint)
                    ForEach(newlyMastered, id: \.self) { title in
                        Label("\(title) mastered", systemImage: "checkmark.seal.fill").foregroundStyle(Theme.mint)
                    }
                    Text("Drills you missed or needed hints for come back first next time.")
                        .foregroundStyle(Theme.muted)
                    Button("Another round") { build() }.buttonStyle(.primary)
                }
            }
            .padding(20)
            .frame(maxWidth: 760, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .scrollDismissesKeyboard(.interactively)
        .screenBackground()
        .navigationTitle(topicID.flatMap { content.topic($0)?.title } ?? "Mixed drills")
        #if os(iOS)
        .navigationBarTitleDisplayMode(.inline)
        #endif
        .onAppear { if !built { build() } }
    }

    private func build() {
        let stats = DrillStats(attempts: attempts)
        var items = GymTopics.open(content: content, progress: progress.byTopic)
        if let topicID { items = items.filter { $0.topic.id == topicID } }
        let pool = items.flatMap { item in item.drills.map { (topic: item.topic, problem: $0) } }
        // Highest priority first; ties shuffled so rounds don't repeat in the same order.
        let ranked = pool.shuffled().sorted { stats.priority($0.problem.id) > stats.priority($1.problem.id) }
        var picked = Array(ranked.prefix(length))
        if topicID != nil {
            // Within one topic, keep the ladder order (easy to hard) among the picked drills.
            let order = Dictionary(uniqueKeysWithValues: pool.enumerated().map { ($1.problem.id, $0) })
            picked.sort { (order[$0.problem.id] ?? 0) < (order[$1.problem.id] ?? 0) }
        }
        queue = picked
        index = 0
        rightCount = 0
        newlyMastered = []
        built = true
    }

    private func grade(_ topic: Topic, _ problem: Problem, _ outcome: ProblemOutcome) {
        context.insert(AttemptLog(problemID: problem.id, topicID: topic.id, context: "gym",
                                  correct: outcome.correct, usedHint: outcome.usedHint, response: outcome.response))
        if outcome.correct { rightCount += 1 }
        try? context.save()
        if GymMastery.check(topicID: topic.id, content: content, progress: progress,
                            attempts: attempts, justSolved: outcome.correct ? problem.id : nil,
                            cards: cards, context: context) {
            newlyMastered.append(topic.title)
            try? context.save()
        }
        index += 1
    }
}
