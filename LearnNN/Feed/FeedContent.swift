import Foundation

// Feed content: short one-screen cards, bundled as Content/Feed/feed-*.json.
// Kept apart from the lesson files so lessons and feed can be written independently.

enum FeedCardKind: String, Codable {
    case tidbit      // an intuition or fact
    case code        // a snippet with a takeaway
    case myth        // "you might think X; actually Y"
    case history     // where an idea came from
    case peek        // a teaser from a later stage
    case quiz        // a quick check with options
}

struct FeedCard: Codable, Identifiable, Hashable {
    var id: String
    var kind: FeedCardKind
    /// The topic the card belongs to, if it maps onto one. Unknown ids fall back to `stageID`.
    var topicID: String?
    var stageID: String
    var title: String
    /// Inline Markdown (bold, italics, `code`). Math is written in Unicode, e.g. "QKᵀ / √d".
    var body: String?
    var code: String?
    /// A one-line formula shown large in monospace.
    var formula: String?
    /// Name of a built-in drawing (see FeedVisual).
    var visual: String?
    /// Quiz only.
    var options: [String]?
    var answer: Int?
    var explanation: String?
}

struct FeedFile: Codable {
    var cards: [FeedCard]
}

/// All feed cards in the app bundle, loaded once.
enum FeedLibrary {
    static var cards: [FeedCard] { loaded.cards }
    static var loadErrors: [String] { loaded.errors }

    private static let loaded: (cards: [FeedCard], errors: [String]) = {
        var loadErrors: [String] = []
        let bundle = Bundle.main
        let urls = (bundle.urls(forResourcesWithExtension: "json", subdirectory: nil) ?? [])
            .filter { $0.lastPathComponent.hasPrefix("feed-") }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        var all: [FeedCard] = []
        var seen = Set<String>()
        for url in urls {
            do {
                let file = try JSONDecoder().decode(FeedFile.self, from: Data(contentsOf: url))
                for card in file.cards where !seen.contains(card.id) {
                    if card.kind == .quiz, !isValidQuiz(card) {
                        loadErrors.append("\(url.lastPathComponent): quiz \(card.id) has bad options/answer")
                        continue
                    }
                    seen.insert(card.id)
                    all.append(card)
                }
            } catch {
                loadErrors.append("\(url.lastPathComponent): \(error)")
            }
        }
        loadErrors.forEach { print("Feed content error: \($0)") }
        return (all, loadErrors)
    }()

    private static func isValidQuiz(_ card: FeedCard) -> Bool {
        guard let options = card.options, let answer = card.answer else { return false }
        return options.count >= 2 && options.indices.contains(answer)
    }
}
