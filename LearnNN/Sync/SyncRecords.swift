import Foundation

// Plain copies of the SwiftData models as they're stored in Firestore, under
// users/{uid}/{collection}/{docID}. Dates are whole milliseconds since 1970 so a
// round trip through the server compares equal and doesn't trigger a rewrite.
//
// Every merge is deterministic and symmetric (merge(a, b) == merge(b, a)), so two
// devices that each merge the other's copy end up with the same record.

protocol SyncRecord: Codable, Equatable {
    static var collection: String { get }
    var key: String { get }
    static func merge(_ a: Self, _ b: Self) -> Self
}

extension SyncRecord {
    /// Firestore document ids can't contain "/" or be "." / "..".
    var documentID: String {
        var allowed = CharacterSet.alphanumerics
        allowed.insert(charactersIn: "-_|:")
        return key.addingPercentEncoding(withAllowedCharacters: allowed) ?? key
    }

    /// Ties between records that differ but have no newer side: pick one by content,
    /// the same way on every device.
    static func tieBreak(_ a: Self, _ b: Self) -> Self {
        let enc = JSONEncoder()
        enc.outputFormatting = .sortedKeys
        let da = (try? enc.encode(a)) ?? Data(), db = (try? enc.encode(b)) ?? Data()
        return da.lexicographicallyPrecedes(db) ? b : a
    }
}

enum Millis {
    static func from(_ date: Date) -> Int64 { Int64((date.timeIntervalSince1970 * 1000).rounded()) }
    static func from(_ date: Date?) -> Int64? { date.map { from($0) } }
    static func date(_ ms: Int64) -> Date { Date(timeIntervalSince1970: Double(ms) / 1000) }
    static func date(_ ms: Int64?) -> Date? { ms.map { date($0) } }
}

private func minOpt(_ a: Int64?, _ b: Int64?) -> Int64? {
    switch (a, b) {
    case let (x?, y?): return min(x, y)
    default: return a ?? b
    }
}

private func maxOpt(_ a: Int64?, _ b: Int64?) -> Int64? {
    switch (a, b) {
    case let (x?, y?): return max(x, y)
    default: return a ?? b
    }
}

// MARK: Topic progress: furthest status wins, earliest dates kept.

struct TopicProgressRecord: SyncRecord {
    static let collection = "topicProgress"
    var topicID: String
    var status: String
    var startedAt: Int64?
    var masteredAt: Int64?
    var conceptDoneAt: Int64?
    var key: String { topicID }

    private static func rank(_ s: String) -> Int {
        switch TopicStatus(rawValue: s) {
        case .locked: 0
        case .available, nil: 1
        case .inProgress: 2
        case .mastered: 3
        }
    }

    static func merge(_ a: Self, _ b: Self) -> Self {
        var status = rank(a.status) >= rank(b.status) ? a.status : b.status
        if rank(a.status) == rank(b.status) { status = min(a.status, b.status) }
        return Self(topicID: a.topicID, status: status,
                    startedAt: minOpt(a.startedAt, b.startedAt),
                    masteredAt: minOpt(a.masteredAt, b.masteredAt),
                    conceptDoneAt: minOpt(a.conceptDoneAt, b.conceptDoneAt))
    }
}

// MARK: Review card: the copy reviewed most recently wins.

struct ReviewCardRecord: SyncRecord {
    static let collection = "reviewCards"
    var topicID: String
    var stability: Double
    var difficulty: Double
    var due: Int64
    var lastReview: Int64?
    var reps: Int
    var lapses: Int
    var key: String { topicID }

    static func merge(_ a: Self, _ b: Self) -> Self {
        let la = a.lastReview ?? .min, lb = b.lastReview ?? .min
        if la != lb { return la > lb ? a : b }
        if a.reps != b.reps { return a.reps > b.reps ? a : b }
        return tieBreak(a, b)
    }
}

// MARK: Feed card state: counters and dates take the max; "saved" follows the
// copy touched last.

struct FeedCardStateRecord: SyncRecord {
    static let collection = "feedCardStates"
    var cardID: String
    var timesSeen: Int
    var lastSeen: Int64?
    var saved: Bool
    var savedAt: Int64?
    var lastAnswered: Int64?
    var lastCorrect: Bool
    var key: String { cardID }

    private var lastTouched: Int64 { max(lastSeen ?? .min, savedAt ?? .min, lastAnswered ?? .min) }

    static func merge(_ a: Self, _ b: Self) -> Self {
        let answered: Self = (a.lastAnswered ?? .min) == (b.lastAnswered ?? .min)
            ? (a.lastCorrect ? a : b)
            : ((a.lastAnswered ?? .min) > (b.lastAnswered ?? .min) ? a : b)
        let saved: Bool
        if a.lastTouched == b.lastTouched { saved = a.saved || b.saved }
        else { saved = a.lastTouched > b.lastTouched ? a.saved : b.saved }
        return Self(cardID: a.cardID,
                    timesSeen: max(a.timesSeen, b.timesSeen),
                    lastSeen: maxOpt(a.lastSeen, b.lastSeen),
                    saved: saved,
                    savedAt: maxOpt(a.savedAt, b.savedAt),
                    lastAnswered: answered.lastAnswered,
                    lastCorrect: answered.lastCorrect)
    }
}

// MARK: Append-only logs and tutor-written cards: never edited, so any copy will do.

struct AttemptLogRecord: SyncRecord {
    static let collection = "attempts"
    var problemID: String
    var topicID: String
    var context: String
    var correct: Bool
    var usedHint: Bool
    var response: String
    var date: Int64
    var key: String { "\(problemID)|\(context)|\(date)" }
    static func merge(_ a: Self, _ b: Self) -> Self { a == b ? a : tieBreak(a, b) }
}

struct SelfExplanationRecord: SyncRecord {
    static let collection = "selfExplanations"
    var topicID: String
    var text: String
    var feedback: String
    var date: Int64
    var key: String { "\(topicID)|\(date)" }
    static func merge(_ a: Self, _ b: Self) -> Self { a == b ? a : tieBreak(a, b) }
}

struct GeneratedFeedCardRecord: SyncRecord {
    static let collection = "generatedFeedCards"
    var cardID: String
    var topicID: String
    var json: String
    var createdAt: Int64
    var key: String { cardID }
    static func merge(_ a: Self, _ b: Self) -> Self { a == b ? a : tieBreak(a, b) }
}
