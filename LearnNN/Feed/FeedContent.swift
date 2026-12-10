import Foundation
import Observation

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

/// All feed cards: the published feed files downloaded earlier (see ContentCache) when
/// there are any, else the files bundled in the app. Observable, so views refresh after
/// a content update.
enum FeedLibrary {
    static var cards: [FeedCard] { Store.shared.cards }
    static var loadErrors: [String] { Store.shared.errors }

    static func reload(bundle: Bundle = .main, cache: ContentCache = .shared) {
        let (cards, errors) = read(bundle: bundle, cache: cache)
        Store.shared.cards = cards
        Store.shared.errors = errors
    }

    @Observable
    final class Store {
        static let shared: Store = {
            let (cards, errors) = FeedLibrary.read(bundle: .main, cache: .shared)
            return Store(cards: cards, errors: errors)
        }()
        var cards: [FeedCard]
        var errors: [String]
        init(cards: [FeedCard], errors: [String]) { self.cards = cards; self.errors = errors }
    }

    /// A published manifest is the complete set of feed files; without one, the bundle's.
    private static func read(bundle: Bundle, cache: ContentCache) -> ([FeedCard], [String]) {
        var loadErrors: [String] = []
        let bundled = (bundle.urls(forResourcesWithExtension: "json", subdirectory: nil) ?? [])
            .filter { $0.lastPathComponent.hasPrefix("feed-") }
        let bundleByName = Dictionary(bundled.map { ($0.deletingPathExtension().lastPathComponent, $0) },
                                      uniquingKeysWith: { a, _ in a })
        let manifest = cache.manifest()
        let names = manifest.map { $0.feedNames.isEmpty ? bundleByName.keys.sorted() : $0.feedNames }
            ?? bundleByName.keys.sorted()

        var all: [FeedCard] = []
        var seen = Set<String>()
        for name in names {
            var sources: [(String, () throws -> Data)] = []
            if let data = cache.data(named: name, manifest: manifest) { sources.append(("\(name) (downloaded)", { data })) }
            if let url = bundleByName[name] { sources.append((url.lastPathComponent, { try Data(contentsOf: url) })) }
            for (label, load) in sources {
                do {
                    let file = try JSONDecoder().decode(FeedFile.self, from: load())
                    for card in file.cards where !seen.contains(card.id) {
                        if card.kind == .quiz, !isValidQuiz(card) {
                            loadErrors.append("\(label): quiz \(card.id) has bad options/answer")
                            continue
                        }
                        seen.insert(card.id)
                        all.append(card)
                    }
                    break
                } catch {
                    loadErrors.append("\(label): \(error)")
                }
            }
        }
        if !loadErrors.isEmpty {
            let report = loadErrors
            Task { @MainActor in
                ErrorReporter.shared.report(message: "Some feed cards couldn't be loaded (\(report.count)).",
                                            detail: report.joined(separator: "\n"), area: "Feed")
            }
        }
        return (all, loadErrors)
    }

    private static func isValidQuiz(_ card: FeedCard) -> Bool {
        guard let options = card.options, let answer = card.answer else { return false }
        return options.count >= 2 && options.indices.contains(answer)
    }
}
