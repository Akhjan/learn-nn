import Foundation
import Observation

@Observable
final class ContentStore {
    private(set) var curriculum: Curriculum
    private(set) var lessons: [String: Lesson]   // keyed by topicID
    private(set) var loadErrors: [String] = []

    init(curriculum: Curriculum, lessons: [String: Lesson], loadErrors: [String] = []) {
        self.curriculum = curriculum
        self.lessons = lessons
        self.loadErrors = loadErrors
    }

    static func loadFromBundle(_ bundle: Bundle = .main) -> ContentStore {
        var errors: [String] = []
        let decoder = JSONDecoder()
        var curriculum = Curriculum(stages: [], topics: [])
        if let url = bundle.url(forResource: "curriculum", withExtension: "json") {
            do { curriculum = try decoder.decode(Curriculum.self, from: Data(contentsOf: url)) }
            catch { errors.append("curriculum.json: \(error)") }
        } else {
            errors.append("curriculum.json missing from bundle")
        }
        var lessons: [String: Lesson] = [:]
        for topic in curriculum.topics {
            guard let file = topic.lessonFile else { continue }
            guard let url = bundle.url(forResource: file, withExtension: "json") else {
                errors.append("\(file).json missing from bundle"); continue
            }
            do { lessons[topic.id] = try decoder.decode(Lesson.self, from: Data(contentsOf: url)) }
            catch { errors.append("\(file).json: \(error)") }
        }
        errors.forEach { print("Content error: \($0)") }
        return ContentStore(curriculum: curriculum, lessons: lessons, loadErrors: errors)
    }

    func topics(in stage: Stage) -> [Topic] {
        curriculum.topics.filter { $0.stageID == stage.id }
    }

    func topic(_ id: String) -> Topic? {
        curriculum.topics.first { $0.id == id }
    }

    /// Prerequisite-graph gating: a topic opens once every prerequisite is mastered.
    func status(of topic: Topic, progress: [String: TopicProgress]) -> TopicStatus {
        if let p = progress[topic.id], p.status == .mastered || p.status == .inProgress {
            return p.status
        }
        let ready = topic.prerequisites.allSatisfy { progress[$0]?.status == .mastered }
        return ready ? .available : .locked
    }

    /// Next topic to learn: the first open topic (in curriculum order) that has a lesson.
    func nextTopic(progress: [String: TopicProgress]) -> Topic? {
        let open = curriculum.topics.filter { topic in
            let s = status(of: topic, progress: progress)
            return (s == .available || s == .inProgress) && lessons[topic.id] != nil
        }
        return open.first { status(of: $0, progress: progress) == .inProgress } ?? open.first
    }
}
