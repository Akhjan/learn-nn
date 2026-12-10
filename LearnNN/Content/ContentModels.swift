import Foundation

// Bundled course content. Lessons are JSON files in Content/Data; text fields are
// Markdown with LaTeX ($inline$ and $$display$$), rendered by MarkdownMathView.

struct Curriculum: Codable {
    var stages: [Stage]
    var topics: [Topic]
}

struct Stage: Codable, Identifiable, Hashable {
    var id: String
    var number: Int
    var title: String
    var track: String          // "code", "math", "ml", "research"
    var summary: String
    var anchorResource: String
    var anchorURL: String?
}

struct Topic: Codable, Identifiable, Hashable {
    var id: String
    var stageID: String
    var title: String
    var summary: String
    var prerequisites: [String]
    var lessonFile: String?     // file name without extension, nil = not written yet
}

struct Lesson: Codable {
    var topicID: String
    var intro: String
    var workedExample: WorkedExample
    var fadedExample: FadedExample
    var practice: [Problem]
    var reviewPool: [Problem]
    var selfExplanation: ExplainPrompt
    /// Consecutive correct answers needed to pass the practice phase.
    var masteryStreak: Int?
    /// Chapters, videos and problem sets to go with the lesson (linked, never copied).
    var resources: [ResourceLink]?
}

extension Lesson {
    /// The concept half of practice: math, shape and explanation questions.
    var conceptProblems: [Problem] { practice.filter { $0.kind != .code } }
    /// The lesson's coding drills, in ladder order (easy to hard).
    var drills: [Problem] { practice.filter { $0.kind == .code } }
    /// Every coding problem the Code gym can draw on: the drills plus the review pool's.
    var gymDrills: [Problem] { drills + reviewPool.filter { $0.kind == .code } }
}

struct ResourceLink: Codable, Hashable {
    var title: String
    var url: String
    var kind: String?           // "read", "watch", "practice"
    var note: String?
}

struct WorkedExample: Codable {
    var title: String
    var problem: String
    var steps: [String]
}

struct FadedExample: Codable {
    var title: String
    var problem: String
    var steps: [FadedStep]
}

/// A step either shows its text, or (when `blank` is set) asks you to supply that step.
struct FadedStep: Codable, Hashable {
    var text: String
    var blank: Answer?
}

enum ProblemKind: String, Codable {
    case math, code, explanation
}

struct Problem: Codable, Identifiable, Hashable {
    var id: String
    var kind: ProblemKind
    var prompt: String
    var answer: Answer?          // math
    var starterCode: String?     // code
    var tests: String?           // code: Python asserts run after your code
    var rubric: [String]?        // explanation
    var hints: [String]?         // offline hints, used when the AI tutor is off
    var solution: String?        // shown only after you've answered
}

struct ExplainPrompt: Codable {
    var prompt: String
    var rubric: [String]
}

struct Answer: Codable, Hashable {
    var value: String
    var tolerance: Double?
    var accepted: [String]?

    /// Numeric answers (incl. simple fractions) compare within tolerance; everything
    /// else compares after normalising case and whitespace, e.g. "(3, 4)" == "(3,4)".
    func matches(_ input: String) -> Bool {
        let candidates = [value] + (accepted ?? [])
        if let given = Answer.number(from: input) {
            for c in candidates {
                if let expected = Answer.number(from: c) {
                    let tol = tolerance ?? max(1e-6, abs(expected) * 1e-4)
                    if abs(given - expected) <= tol { return true }
                }
            }
        }
        let norm = Answer.normalize(input)
        return candidates.contains { Answer.normalize($0) == norm }
    }

    static func normalize(_ s: String) -> String {
        s.lowercased().filter { !$0.isWhitespace }
    }

    static func number(from s: String) -> Double? {
        let t = s.trimmingCharacters(in: .whitespaces)
        if let d = Double(t) { return d }
        let parts = t.split(separator: "/")
        if parts.count == 2,
           let a = Double(parts[0].trimmingCharacters(in: .whitespaces)),
           let b = Double(parts[1].trimmingCharacters(in: .whitespaces)), b != 0 {
            return a / b
        }
        return nil
    }
}
