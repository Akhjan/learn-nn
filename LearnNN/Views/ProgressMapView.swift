import SwiftUI
import SwiftData

/// The prerequisite graph, shown stage by stage. Locked topics name what they're waiting on.
struct ProgressMapView: View {
    @Environment(ContentStore.self) private var content
    @Query private var progress: [TopicProgress]

    var body: some View {
        let progressMap = progress.byTopic
        List {
            ForEach(content.curriculum.stages.sorted { $0.number < $1.number }) { stage in
                Section {
                    let topics = content.topics(in: stage)
                    if topics.isEmpty {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(stage.summary).font(.subheadline)
                            anchorLink(stage)
                            Text("Lessons coming soon").font(.caption).foregroundStyle(.secondary)
                        }
                    } else {
                        ForEach(topics) { topic in
                            row(topic, status: content.status(of: topic, progress: progressMap))
                        }
                        anchorLink(stage)
                    }
                } header: {
                    Text("Stage \(stage.number): \(stage.title)")
                }
            }
        }
        .navigationTitle("Progress map")
    }

    @ViewBuilder
    private func anchorLink(_ stage: Stage) -> some View {
        if let s = stage.anchorURL, let url = URL(string: s) {
            Link(destination: url) {
                Label("Anchor: \(stage.anchorResource)", systemImage: "book").font(.caption)
            }
        } else {
            Label("Anchor: \(stage.anchorResource)", systemImage: "book").font(.caption).foregroundStyle(.secondary)
        }
    }

    @ViewBuilder
    private func row(_ topic: Topic, status: TopicStatus) -> some View {
        let label = TopicRow(topic: topic, status: status,
                             waitingOn: topic.prerequisites.compactMap { content.topic($0)?.title },
                             hasLesson: content.lessons[topic.id] != nil)
        if status != .locked, let lesson = content.lessons[topic.id] {
            NavigationLink { LessonView(topic: topic, lesson: lesson) } label: { label }
        } else {
            label
        }
    }
}

private struct TopicRow: View {
    let topic: Topic
    let status: TopicStatus
    let waitingOn: [String]
    let hasLesson: Bool

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: icon).foregroundStyle(color).frame(width: 24)
            VStack(alignment: .leading, spacing: 2) {
                Text(topic.title).foregroundStyle(status == .locked ? .secondary : .primary)
                if status == .locked && !waitingOn.isEmpty {
                    Text("Needs: \(waitingOn.joined(separator: ", "))").font(.caption).foregroundStyle(.secondary)
                } else if !hasLesson {
                    Text("Lesson not written yet").font(.caption).foregroundStyle(.secondary)
                }
            }
        }
    }

    private var icon: String {
        switch status {
        case .locked: "lock"
        case .available: "circle"
        case .inProgress: "circle.lefthalf.filled"
        case .mastered: "checkmark.circle.fill"
        }
    }

    private var color: Color {
        switch status {
        case .locked: .secondary
        case .available: .accentColor
        case .inProgress: .orange
        case .mastered: .green
        }
    }
}
