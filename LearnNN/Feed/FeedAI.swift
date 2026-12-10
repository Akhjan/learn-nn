import Foundation
import SwiftData

/// A feed card the tutor wrote, stored as JSON so it syncs like the other records.
@Model
final class GeneratedFeedCard {
    var cardID: String = ""
    var topicID: String = ""
    var json: String = ""
    var createdAt: Date = Date.now

    /// Empty record for sync to fill in.
    init(cardID: String) {
        self.cardID = cardID
    }

    @MainActor
    init(card: FeedCard) {
        cardID = card.id
        topicID = card.topicID ?? ""
        json = (try? String(data: JSONEncoder().encode(card), encoding: .utf8)) ?? ""
    }

    @MainActor
    var card: FeedCard? {
        guard let data = json.data(using: .utf8) else { return nil }
        return try? JSONDecoder().decode(FeedCard.self, from: data)
    }
}

/// Tops up the feed with tutor-written cards when the bundled ones for your current
/// topic are mostly seen. Opt-in (Settings), uses your API key, at most one batch per
/// topic every 12 hours.
enum FeedAI {
    static let enabledKey = "feedAICards"
    private static let lastRunKey = "feedAILastRun"
    private static var running: Set<String> = []

    static var isEnabled: Bool { UserDefaults.standard.bool(forKey: enabledKey) }

    /// Starts a background batch for `topic` if it's due one. New cards land in SwiftData
    /// and show up from the next session on.
    static func topUpIfNeeded(topic: Topic, lesson: Lesson?, existing: [FeedCard],
                              states: [String: FeedCardState], context: ModelContext, now: Date = .now) {
        let tutor = ClaudeTutor()
        guard isEnabled, tutor.isConfigured, !running.contains(topic.id) else { return }
        var lastRuns = UserDefaults.standard.dictionary(forKey: lastRunKey) as? [String: Double] ?? [:]
        if let last = lastRuns[topic.id], now.timeIntervalSince1970 - last < 12 * 3600 { return }

        let forTopic = existing.filter { $0.topicID == topic.id }
        let fresh = forTopic.filter { card in
            guard let seen = states[card.id]?.lastSeen else { return true }
            return now.timeIntervalSince(seen) > 3 * 86_400
        }
        guard fresh.count < 4 else { return }

        running.insert(topic.id)
        lastRuns[topic.id] = now.timeIntervalSince1970
        UserDefaults.standard.set(lastRuns, forKey: lastRunKey)

        let titles = forTopic.map(\.title)
        Task {
            defer { running.remove(topic.id) }
            do {
                let cards = try await tutor.generateFeedCards(topic: topic, lesson: lesson, avoidTitles: titles)
                for card in cards { context.insert(GeneratedFeedCard(card: card)) }
                try? context.save()
            } catch {
                ErrorReporter.shared.report(error, area: "AI feed cards", context: ["topic": topic.id])
            }
        }
    }
}

extension ClaudeTutor {
    private static let feedWriterPrompt = """
    You write cards for a vertical swipe feed in a personal study app for someone learning \
    machine learning from NumPy up to Transformers. Each card fits on one phone screen and \
    teaches one idea. Be accurate above all: only state facts you are sure of, and make every \
    quiz have exactly one correct option. Write math in plain Unicode (x², √d, Σ, θ, Aᵀ), \
    never LaTeX. Use inline Markdown only (**bold**, *italics*, `code`).
    """

    /// One batch of new cards for a topic, as structured JSON.
    func generateFeedCards(topic: Topic, lesson: Lesson?, avoidTitles: [String], count: Int = 8) async throws -> [FeedCard] {
        var user = "Topic: \(topic.title)\nSummary: \(topic.summary)\n"
        if let lesson {
            user += "\nLesson intro:\n\(lesson.intro.prefix(2500))\n"
            user += "\nWorked example: \(lesson.workedExample.title)\n"
        }
        if !avoidTitles.isEmpty {
            user += "\nCards that already exist (don't repeat these ideas):\n" + avoidTitles.map { "- \($0)" }.joined(separator: "\n") + "\n"
        }
        user += """

        Write \(count) new cards: about 5 that teach (kinds tidbit, code, myth or history) and 3 quizzes.
        Rules: title under 70 characters; body under 280 characters; code under 8 short lines \
        (NumPy, `import numpy as np` assumed); formula is optional, one short line.
        Quizzes: 2 to 4 short options, answer is the 0-based index of the one correct option, \
        explanation under 200 characters says why. Mix up which position is correct.
        Use an empty string for any field a card doesn't need, an empty options list and answer -1 for non-quizzes.
        """

        let cardSchema: [String: Any] = [
            "type": "object",
            "properties": [
                "kind": ["type": "string", "enum": ["tidbit", "code", "myth", "history", "quiz"]],
                "title": ["type": "string"],
                "body": ["type": "string"],
                "code": ["type": "string"],
                "formula": ["type": "string"],
                "options": ["type": "array", "items": ["type": "string"]],
                "answer": ["type": "integer"],
                "explanation": ["type": "string"],
            ],
            "required": ["kind", "title", "body", "code", "formula", "options", "answer", "explanation"],
            "additionalProperties": false,
        ]
        let schema: [String: Any] = [
            "type": "object",
            "properties": ["cards": ["type": "array", "items": cardSchema]],
            "required": ["cards"],
            "additionalProperties": false,
        ]

        let text = try await send(user: user, maxTokens: 8000, system: Self.feedWriterPrompt,
                                  outputFormat: ["type": "json_schema", "schema": schema])
        return Self.parseCards(text, topic: topic)
    }

    static func parseCards(_ text: String, topic: Topic) -> [FeedCard] {
        guard let data = text.data(using: .utf8),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let raw = json["cards"] as? [[String: Any]] else { return [] }
        let stamp = Int(Date.now.timeIntervalSince1970)
        return raw.enumerated().compactMap { i, c in
            guard let kindRaw = c["kind"] as? String, let kind = FeedCardKind(rawValue: kindRaw),
                  let title = (c["title"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines), !title.isEmpty
            else { return nil }
            func field(_ k: String) -> String? {
                let v = (c[k] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                return v.isEmpty ? nil : v
            }
            var card = FeedCard(id: "ai-\(topic.id)-\(stamp)-\(i)", kind: kind, topicID: topic.id, stageID: topic.stageID,
                                title: title, body: field("body"), code: field("code"), formula: field("formula"))
            if kind == .quiz {
                let options = (c["options"] as? [String] ?? []).filter { !$0.isEmpty }
                guard options.count >= 2, let answer = c["answer"] as? Int, options.indices.contains(answer) else { return nil }
                card.options = options
                card.answer = answer
                card.explanation = field("explanation")
            }
            return card
        }
    }
}
