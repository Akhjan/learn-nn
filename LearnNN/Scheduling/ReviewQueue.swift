import Foundation

struct ReviewItem: Identifiable {
    let id = UUID()
    let card: ReviewCard
    let topic: Topic
    let problem: Problem
}

enum ReviewQueue {
    /// Due cards, interleaved so the same topic never appears twice in a row when
    /// avoidable, each paired with a fresh problem from the topic's review pool.
    static func build(cards: [ReviewCard], content: ContentStore, now: Date = .now, limit: Int = 30) -> [ReviewItem] {
        let due = cards.filter { $0.due <= now }.shuffled()
        var items: [ReviewItem] = []
        for card in due.prefix(limit) {
            guard let topic = content.topic(card.topicID),
                  let lesson = content.lessons[card.topicID] else { continue }
            let pool = lesson.reviewPool.isEmpty ? lesson.practice : lesson.reviewPool
            guard let problem = pool.randomElement() else { continue }
            items.append(ReviewItem(card: card, topic: topic, problem: problem))
        }
        return interleave(items)
    }

    private static func interleave(_ items: [ReviewItem]) -> [ReviewItem] {
        var remaining = items
        var result: [ReviewItem] = []
        while !remaining.isEmpty {
            let last = result.last?.topic.id
            let index = remaining.firstIndex { $0.topic.id != last } ?? 0
            result.append(remaining.remove(at: index))
        }
        return result
    }
}
