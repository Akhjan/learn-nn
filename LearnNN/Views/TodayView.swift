import SwiftUI
import SwiftData

struct TodayView: View {
    @Environment(ContentStore.self) private var content
    @Query private var progress: [TopicProgress]
    @Query private var cards: [ReviewCard]
    @Query(sort: \AttemptLog.date, order: .reverse) private var attempts: [AttemptLog]

    var body: some View {
        let progressMap = progress.byTopic
        let dueCount = cards.filter { $0.due <= .now }.count
        let streak = Streak.current(from: attempts)
        let mastered = progress.filter { $0.status == .mastered }.count

        List {
            Section {
                HStack(spacing: 24) {
                    StatTile(value: "\(streak)", label: streak == 1 ? "day streak" : "day streak", symbol: "flame")
                    StatTile(value: "\(dueCount)", label: "reviews due", symbol: "clock.arrow.circlepath")
                    StatTile(value: "\(mastered)", label: "topics mastered", symbol: "checkmark.seal")
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 6)
            }

            if dueCount > 0 {
                Section("Reviews first") {
                    NavigationLink {
                        ReviewSessionView()
                    } label: {
                        Label("Review \(dueCount) topic\(dueCount == 1 ? "" : "s")", systemImage: "arrow.trianglehead.2.clockwise.rotate.90")
                    }
                }
            }

            Section("Continue learning") {
                if let topic = content.nextTopic(progress: progressMap), let lesson = content.lessons[topic.id] {
                    NavigationLink {
                        LessonView(topic: topic, lesson: lesson)
                    } label: {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(topic.title).font(.headline)
                            Text(topic.summary).font(.subheadline).foregroundStyle(.secondary)
                        }
                    }
                } else {
                    Text("Every lesson written so far is done. More content is coming.")
                        .foregroundStyle(.secondary)
                }
            }

            if !content.loadErrors.isEmpty {
                Section("Content problems") {
                    ForEach(content.loadErrors, id: \.self) { Text($0).font(.caption).foregroundStyle(.red) }
                }
            }
        }
        .navigationTitle("Today")
    }
}

private struct StatTile: View {
    let value: String
    let label: String
    let symbol: String

    var body: some View {
        VStack(spacing: 4) {
            Image(systemName: symbol).foregroundStyle(.tint)
            Text(value).font(.title2.bold()).monospacedDigit()
            Text(label).font(.caption).foregroundStyle(.secondary)
        }
    }
}
