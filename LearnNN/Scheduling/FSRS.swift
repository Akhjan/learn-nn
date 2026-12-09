import Foundation

/// FSRS-5 spaced-repetition scheduler (Free Spaced Repetition Scheduler), on device.
/// Formulas follow the open-spaced-repetition reference implementation; default weights
/// are the published FSRS-5 defaults. Same-day (short-term) steps are left out: a lapse
/// is scheduled for the next day at the earliest.
nonisolated struct FSRS {
    enum Rating: Int, CaseIterable {
        case again = 1, hard, good, easy
    }

    struct CardState: Equatable {
        var stability: Double = 0
        var difficulty: Double = 0
        var lastReview: Date?
        var due: Date = .now
        var reps: Int = 0
        var lapses: Int = 0
    }

    static let defaultWeights: [Double] = [
        0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046, 1.54575, 0.1192,
        1.01925, 1.9395, 0.11, 0.29605, 2.2698, 0.2315, 2.9898, 0.51655, 0.6621,
    ]

    var w: [Double] = FSRS.defaultWeights
    var desiredRetention: Double = 0.9
    var maximumIntervalDays: Double = 36500

    let decay = -0.5
    let factor = 19.0 / 81.0

    /// Probability of recall after `elapsedDays` for a memory with stability `s`.
    func retrievability(elapsedDays t: Double, stability s: Double) -> Double {
        guard s > 0 else { return 0 }
        return pow(1 + factor * t / s, decay)
    }

    /// Days until recall probability falls to `desiredRetention`.
    func intervalDays(stability s: Double) -> Double {
        let raw = s / factor * (pow(desiredRetention, 1 / decay) - 1)
        return min(max(raw.rounded(), 1), maximumIntervalDays)
    }

    func schedule(_ card: CardState, rating: Rating, now: Date = .now) -> CardState {
        var next = card
        let g = Double(rating.rawValue)
        if card.reps == 0 || card.stability <= 0 {
            next.stability = initialStability(rating)
            next.difficulty = initialDifficulty(g)
        } else {
            let elapsed = max(0, now.timeIntervalSince(card.lastReview ?? now) / 86_400)
            let r = retrievability(elapsedDays: elapsed, stability: card.stability)
            next.difficulty = nextDifficulty(card.difficulty, g)
            if rating == .again {
                next.stability = forgetStability(card.difficulty, card.stability, r)
                next.lapses += 1
            } else {
                next.stability = recallStability(card.difficulty, card.stability, r, rating)
            }
        }
        next.reps += 1
        next.lastReview = now
        next.due = now.addingTimeInterval(intervalDays(stability: next.stability) * 86_400)
        return next
    }

    // MARK: - Model

    private func initialStability(_ rating: Rating) -> Double {
        max(w[rating.rawValue - 1], 0.1)
    }

    private func initialDifficulty(_ g: Double) -> Double {
        clampD(w[4] - exp(w[5] * (g - 1)) + 1)
    }

    private func nextDifficulty(_ d: Double, _ g: Double) -> Double {
        let delta = -w[6] * (g - 3)
        let damped = d + delta * (10 - d) / 9          // linear damping
        return clampD(w[7] * initialDifficulty(4) + (1 - w[7]) * damped)   // mean reversion
    }

    private func recallStability(_ d: Double, _ s: Double, _ r: Double, _ rating: Rating) -> Double {
        let hardPenalty = rating == .hard ? w[15] : 1
        let easyBonus = rating == .easy ? w[16] : 1
        return s * (1 + exp(w[8]) * (11 - d) * pow(s, -w[9]) * (exp(w[10] * (1 - r)) - 1) * hardPenalty * easyBonus)
    }

    private func forgetStability(_ d: Double, _ s: Double, _ r: Double) -> Double {
        let sf = w[11] * pow(d, -w[12]) * (pow(s + 1, w[13]) - 1) * exp(w[14] * (1 - r))
        return min(max(sf, 0.1), s)
    }

    private func clampD(_ d: Double) -> Double { min(max(d, 1), 10) }
}

extension FSRS.Rating {
    /// Ratings are derived from performance, not self-reported: wrong = again,
    /// right with a hint = hard, right unaided = good.
    static func from(correct: Bool, usedHint: Bool) -> FSRS.Rating {
        guard correct else { return .again }
        return usedHint ? .hard : .good
    }
}
