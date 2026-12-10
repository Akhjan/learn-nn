import Foundation
import SwiftData

// SwiftData models. CloudKit sync rules apply: every property has a default,
// no @Attribute(.unique), and no required relationships. Records point at
// bundled content by string id (topicID / problemID).

enum TopicStatus: String, Codable {
    case locked, available, inProgress, mastered
}

@Model
final class TopicProgress {
    var topicID: String = ""
    var statusRaw: String = TopicStatus.available.rawValue
    var startedAt: Date?
    var masteredAt: Date?
    /// Set when the concept half of a lesson is done in "concepts only" mode. The topic is
    /// mastered once its drills are solved too (in the lesson or the Code gym).
    var conceptDoneAt: Date?

    init(topicID: String) {
        self.topicID = topicID
    }

    var status: TopicStatus {
        get { TopicStatus(rawValue: statusRaw) ?? .available }
        set { statusRaw = newValue.rawValue }
    }
}

/// One FSRS memory card per mastered topic. Each review shows a fresh problem
/// from that topic's review pool, so you recall the skill, not one answer.
@Model
final class ReviewCard {
    var topicID: String = ""
    var stability: Double = 0
    var difficulty: Double = 0
    var due: Date = Date.now
    var lastReview: Date?
    var reps: Int = 0
    var lapses: Int = 0

    init(topicID: String) {
        self.topicID = topicID
    }

    var memoryState: FSRS.CardState {
        FSRS.CardState(stability: stability, difficulty: difficulty, lastReview: lastReview,
                       due: due, reps: reps, lapses: lapses)
    }

    func apply(_ state: FSRS.CardState) {
        stability = state.stability
        difficulty = state.difficulty
        lastReview = state.lastReview
        due = state.due
        reps = state.reps
        lapses = state.lapses
    }
}

@Model
final class AttemptLog {
    var problemID: String = ""
    var topicID: String = ""
    var context: String = "lesson"   // "lesson" or "review"
    var correct: Bool = false
    var usedHint: Bool = false
    var response: String = ""
    var date: Date = Date.now

    init(problemID: String, topicID: String, context: String, correct: Bool, usedHint: Bool, response: String) {
        self.problemID = problemID
        self.topicID = topicID
        self.context = context
        self.correct = correct
        self.usedHint = usedHint
        self.response = response
    }
}

/// Typed self-explanations ("explain it like you'd teach it").
@Model
final class SelfExplanation {
    var topicID: String = ""
    var text: String = ""
    var feedback: String = ""
    var date: Date = Date.now

    init(topicID: String, text: String, feedback: String) {
        self.topicID = topicID
        self.text = text
        self.feedback = feedback
    }
}

enum Persistence {
    static let schema = Schema([TopicProgress.self, ReviewCard.self, AttemptLog.self, SelfExplanation.self, FeedCardState.self, GeneratedFeedCard.self])

    /// iCloud sync is off while the app is signed with a free Personal Team, which can't
    /// use the iCloud or Push Notifications capabilities. To turn it back on with a paid
    /// Apple Developer account: set this to true, restore the three entitlement keys in
    /// LearnNN.entitlements (com.apple.developer.icloud-container-identifiers =
    /// [iCloud.ax74n.LearnNN], com.apple.developer.icloud-services = [CloudKit],
    /// aps-environment = development), and add UIBackgroundModes = [remote-notification]
    /// back to Info.plist.
    static let iCloudSyncEnabled = false

    /// With sync enabled, uses CloudKit (iCloud container from the entitlements) when
    /// signing allows it and falls back to a local-only store so the app always launches.
    /// With sync disabled, always uses the local store on this device.
    static func makeContainer() -> ModelContainer {
        if iCloudSyncEnabled {
            do {
                let cloud = ModelConfiguration(schema: schema, cloudKitDatabase: .automatic)
                return try ModelContainer(for: schema, configurations: cloud)
            } catch {
                print("CloudKit store unavailable, using local store: \(error)")
            }
        }
        let local = ModelConfiguration(schema: schema, cloudKitDatabase: .none)
        do {
            return try ModelContainer(for: schema, configurations: local)
        } catch {
            fatalError("Could not create local store: \(error)")
        }
    }
}

enum Streak {
    /// Consecutive days with at least one attempt, ending today (or yesterday, so the
    /// streak doesn't look broken before you've studied today).
    static func current(from attempts: [AttemptLog], calendar: Calendar = .current, now: Date = .now) -> Int {
        let days = Set(attempts.map { calendar.startOfDay(for: $0.date) })
        var day = calendar.startOfDay(for: now)
        if !days.contains(day) {
            guard let yesterday = calendar.date(byAdding: .day, value: -1, to: day), days.contains(yesterday) else { return 0 }
            day = yesterday
        }
        var count = 0
        while days.contains(day) {
            count += 1
            guard let previous = calendar.date(byAdding: .day, value: -1, to: day) else { break }
            day = previous
        }
        return count
    }
}
