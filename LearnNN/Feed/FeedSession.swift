import Foundation
import SwiftData

/// Per-card feed history, synced like the other study records (CloudKit rules: defaults
/// on every property, no unique constraints).
@Model
final class FeedCardState {
    var cardID: String = ""
    var timesSeen: Int = 0
    var lastSeen: Date?
    var saved: Bool = false
    var savedAt: Date?
    var lastAnswered: Date?
    var lastCorrect: Bool = false

    init(cardID: String) {
        self.cardID = cardID
    }
}

enum FeedFilter: Hashable {
    case forYou
    case stage(String)
    case peekAhead
    case saved
}

/// One page in the feed.
enum FeedItem: Identifiable, Hashable {
    case card(FeedCard, isDueReview: Bool, slot: Int)
    case end(batch: Int)

    var id: String {
        switch self {
        case .card(let card, _, let slot): "\(slot)-\(card.id)"
        case .end(let batch): "end-\(batch)"
        }
    }
}

/// Picks a session of cards. Weighted toward topics you're on now or finished recently,
/// with due reviews pulled in as quiz cards, a quick check about every third card, at
/// most one peek-ahead teaser, and recently seen cards pushed back.
enum FeedBuilder {
    static let sessionLength = 12

    struct Context {
        var content: ContentStore
        var progress: [String: TopicProgress]
        var reviewCards: [ReviewCard]
        var states: [String: FeedCardState]
        var now: Date = .now
    }

    static func session(_ filter: FeedFilter, ctx: Context, library: [FeedCard] = FeedLibrary.cards,
                        exclude: Set<String> = [], length: Int = sessionLength) -> [FeedCard] {
        let all = library.filter { !exclude.contains($0.id) }
        switch filter {
        case .saved:
            return all
                .filter { ctx.states[$0.id]?.saved == true }
                .sorted { (ctx.states[$0.id]?.savedAt ?? .distantPast) > (ctx.states[$1.id]?.savedAt ?? .distantPast) }
        case .peekAhead:
            let open = Set(ctx.content.curriculum.stages.map(\.id).filter { stageOpen($0, ctx) })
            return Array(all.filter { $0.kind == .peek || ($0.kind == .history && !open.contains(stage(of: $0, ctx))) }
                .shuffled().prefix(length))
        case .stage(let stageID):
            return pick(from: all.filter { stage(of: $0, ctx) == stageID }, ctx: ctx, length: length, maxPeeks: 0)
        case .forYou:
            return pick(from: all, ctx: ctx, length: length, maxPeeks: 1)
        }
    }

    /// Topics whose review card is due, by topic id.
    static func dueTopics(_ ctx: Context) -> Set<String> {
        Set(ctx.reviewCards.filter { $0.due <= ctx.now }.map(\.topicID))
    }

    static func stage(of card: FeedCard, _ ctx: Context) -> String {
        if let t = card.topicID, let topic = ctx.content.topic(t) { return topic.stageID }
        return card.stageID
    }

    // MARK: - Weighting

    private static func weight(_ card: FeedCard, ctx: Context, due: Set<String>) -> Double {
        var w = baseWeight(card, ctx: ctx, due: due)
        guard w > 0 else { return 0 }
        if let s = ctx.states[card.id] {
            if let seen = s.lastSeen {
                let days = ctx.now.timeIntervalSince(seen) / 86_400
                w *= days < 1 ? 0.05 : days < 3 ? 0.3 : days < 7 ? 0.7 : 1
            }
            if card.kind == .quiz, s.lastCorrect, let a = s.lastAnswered,
               ctx.now.timeIntervalSince(a) < 7 * 86_400 {
                w *= 0.3
            }
        } else {
            w *= 1.5   // never seen
        }
        return w
    }

    private static func baseWeight(_ card: FeedCard, ctx: Context, due: Set<String>) -> Double {
        let stageStatus = stageOpen(stage(of: card, ctx), ctx)
        if card.kind == .peek { return stageStatus ? 0.8 : 0.6 }
        if card.kind == .history, !stageStatus { return 0.6 }   // stories from later stages are fine early

        if let t = card.topicID, let topic = ctx.content.topic(t) {
            if card.kind == .quiz, due.contains(t) { return 6 }
            switch ctx.content.status(of: topic, progress: ctx.progress) {
            case .inProgress: return 4
            case .available: return 3
            case .mastered:
                let recent = ctx.progress[t]?.masteredAt.map { ctx.now.timeIntervalSince($0) < 14 * 86_400 } ?? false
                return recent ? 2.5 : 1.5
            case .locked:
                // Coming up soon in a stage you've opened: a light preview.
                return stageStatus ? (card.kind == .quiz ? 0.6 : 1.2) : 0
            }
        }
        return stageStatus ? 2 : 0
    }

    /// A stage is open once any of its topics is available, in progress or mastered.
    private static func stageOpen(_ stageID: String, _ ctx: Context) -> Bool {
        ctx.content.curriculum.topics
            .filter { $0.stageID == stageID }
            .contains { ctx.content.status(of: $0, progress: ctx.progress) != .locked }
    }

    // MARK: - Picking

    private static func pick(from pool: [FeedCard], ctx: Context, length: Int, maxPeeks: Int) -> [FeedCard] {
        let due = dueTopics(ctx)
        var quizzes = pool.filter { $0.kind == .quiz }.map { ($0, weight($0, ctx: ctx, due: due)) }.filter { $0.1 > 0 }
        var others = pool.filter { $0.kind != .quiz }.map { ($0, weight($0, ctx: ctx, due: due)) }.filter { $0.1 > 0 }
        var peeks = 0
        var result: [FeedCard] = []

        for slot in 0..<length {
            let wantQuiz = slot % 3 == 2
            let lastTopic = result.last.map { $0.topicID ?? $0.stageID }
            var chosen: FeedCard?
            if wantQuiz { chosen = draw(&quizzes, avoiding: lastTopic) ?? draw(&others, avoiding: lastTopic) }
            else { chosen = draw(&others, avoiding: lastTopic) ?? draw(&quizzes, avoiding: lastTopic) }
            guard let card = chosen else { break }
            result.append(card)
            if card.kind == .peek {
                peeks += 1
                if peeks >= maxPeeks { others.removeAll { $0.0.kind == .peek } }
            }
        }
        if maxPeeks == 0 { result.removeAll { $0.kind == .peek } }
        return result
    }

    /// Weighted draw without replacement; skips the previous card's topic when it can.
    private static func draw(_ pool: inout [(FeedCard, Double)], avoiding topic: String?) -> FeedCard? {
        guard !pool.isEmpty else { return nil }
        var candidates = pool.indices.filter { (pool[$0].0.topicID ?? pool[$0].0.stageID) != topic }
        if candidates.isEmpty { candidates = Array(pool.indices) }
        let total = candidates.reduce(0) { $0 + pool[$1].1 }
        var r = Double.random(in: 0..<max(total, .leastNonzeroMagnitude))
        for i in candidates {
            r -= pool[i].1
            if r < 0 { return pool.remove(at: i).0 }
        }
        return pool.remove(at: candidates.last!).0
    }
}

/// What a feed quiz answer does to your study data.
enum FeedGrader {
    /// Logs the attempt, and updates the topic's FSRS card: a due card is reviewed
    /// (right = good, wrong = again); a not-yet-due card is only pulled forward on a miss.
    static func record(card: FeedCard, chosen: Int, reviewCards: [ReviewCard], state: FeedCardState,
                       context: ModelContext, now: Date = .now) -> Bool {
        let correct = chosen == card.answer
        let response = card.options?[safe: chosen] ?? "\(chosen)"
        context.insert(AttemptLog(problemID: card.id, topicID: card.topicID ?? card.stageID, context: "feed",
                                  correct: correct, usedHint: false, response: response))
        state.lastAnswered = now
        state.lastCorrect = correct

        if let topicID = card.topicID, let review = reviewCards.first(where: { $0.topicID == topicID }) {
            let isDue = review.due <= now
            if isDue || !correct {
                let rating = FSRS.Rating.from(correct: correct, usedHint: false)
                let scheduler = FSRS(desiredRetention: SettingsKeys.desiredRetention)
                review.apply(scheduler.schedule(review.memoryState, rating: rating, now: now))
            }
        }
        try? context.save()
        return correct
    }
}

extension Array {
    subscript(safe index: Int) -> Element? { indices.contains(index) ? self[index] : nil }
}
