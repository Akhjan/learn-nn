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

    /// Loads published content downloaded earlier (see ContentCache), falling back file by
    /// file to the JSON bundled in the app.
    static func load(bundle: Bundle = .main, cache: ContentCache = .shared) -> ContentStore {
        let (curriculum, lessons, errors) = read(bundle: bundle, cache: cache)
        return ContentStore(curriculum: curriculum, lessons: lessons, loadErrors: errors)
    }

    /// Re-reads everything after a content update.
    func reload(bundle: Bundle = .main, cache: ContentCache = .shared) {
        let (curriculum, lessons, errors) = Self.read(bundle: bundle, cache: cache)
        self.curriculum = curriculum
        self.lessons = lessons
        self.loadErrors = errors
    }

    private static func read(bundle: Bundle, cache: ContentCache) -> (Curriculum, [String: Lesson], [String]) {
        var errors: [String] = []
        let decoder = JSONDecoder()
        let manifest = cache.manifest()

        /// Downloaded copy first; if it is missing or won't decode, the bundled file.
        func decode<T: Decodable>(_ type: T.Type, _ name: String) -> T? {
            if let data = cache.data(named: name, manifest: manifest) {
                do { return try decoder.decode(type, from: data) }
                catch { errors.append("\(name) (downloaded): \(error)") }
            }
            guard let url = bundle.url(forResource: name, withExtension: "json") else {
                errors.append("\(name).json missing from bundle"); return nil
            }
            do { return try decoder.decode(type, from: Data(contentsOf: url)) }
            catch { errors.append("\(name).json: \(error)"); return nil }
        }

        let curriculum = decode(Curriculum.self, "curriculum") ?? Curriculum(stages: [], topics: [])
        var lessons: [String: Lesson] = [:]
        for topic in curriculum.topics {
            guard let file = topic.lessonFile else { continue }
            lessons[topic.id] = decode(Lesson.self, file)
        }
        if !errors.isEmpty {
            let report = errors
            Task { @MainActor in
                ErrorReporter.shared.report(message: "Some lessons couldn't be loaded (\(report.count)).",
                                            detail: report.joined(separator: "\n"), area: "Lessons",
                                            context: ["contentVersion": "\(manifest?.version ?? 0)"])
            }
        }
        return (curriculum, lessons, errors)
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
