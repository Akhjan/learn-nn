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

        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                header(streak: streak)
                continueCard(progressMap)
                HStack(spacing: 12) {
                    NavigationLink { ReviewSessionView() } label: {
                        StatCard(value: "\(dueCount)", suffix: nil, label: dueCount == 1 ? "review due" : "reviews due",
                                 symbol: "arrow.trianglehead.2.clockwise.rotate.90", tint: Theme.accentText, tintBg: Theme.accentTintStrong)
                    }
                    .buttonStyle(.plain)
                    .disabled(dueCount == 0)
                    StatCard(value: "\(mastered)", suffix: " / \(content.curriculum.topics.count)", label: "topics mastered",
                             symbol: "checkmark.circle", tint: Theme.mint, tintBg: Theme.mintTint)
                }
                WeekChart(attempts: attempts)

                if !content.loadErrors.isEmpty {
                    VStack(alignment: .leading, spacing: 6) {
                        Eyebrow("Content problems", color: Theme.amber)
                        ForEach(content.loadErrors, id: \.self) { Text($0).font(.caption).foregroundStyle(Theme.body) }
                    }
                    .card(fill: Theme.amberTint, stroke: Theme.amberBorder)
                }
            }
            .padding(.horizontal, 20)
            .padding(.bottom, 24)
            .frame(maxWidth: 640)
            .frame(maxWidth: .infinity)
        }
        .screenBackground()
        #if os(iOS)
        .toolbar(.hidden, for: .navigationBar)
        #endif
    }

    private func header(streak: Int) -> some View {
        HStack(alignment: .bottom) {
            VStack(alignment: .leading, spacing: 4) {
                Text(Date.now, format: .dateTime.weekday(.wide).day().month(.wide))
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(Theme.muted)
                Text("Today")
                    .font(Theme.display(34))
                    .tracking(-0.6)
                    .foregroundStyle(Theme.text)
            }
            Spacer()
            HStack(spacing: 6) {
                Image(systemName: "flame")
                Text(streak == 1 ? "1 day" : "\(streak) days")
            }
            .font(.system(size: 14, weight: .semibold))
            .foregroundStyle(Theme.amber)
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(Theme.amberTint, in: Capsule())
            .overlay(Capsule().stroke(Theme.amberBorder, lineWidth: 1))
            .accessibilityLabel("\(streak) day streak")
        }
        .padding(.top, 16)
    }

    @ViewBuilder
    private func continueCard(_ progressMap: [String: TopicProgress]) -> some View {
        if let topic = content.nextTopic(progress: progressMap), let lesson = content.lessons[topic.id] {
            let stage = content.curriculum.stages.first { $0.id == topic.stageID }
            let stageTopics = stage.map { content.topics(in: $0) } ?? [topic]
            let done = stageTopics.filter { progressMap[$0.id]?.status == .mastered }.count
            let inProgress = progressMap[topic.id]?.status == .inProgress
            VStack(alignment: .leading, spacing: 16) {
                HStack {
                    Eyebrow(inProgress ? "Continue · Stage \(stage?.number ?? 1)" : "Up next · Stage \(stage?.number ?? 1)")
                    Spacer()
                    Text("\(done) / \(stageTopics.count)")
                        .font(Theme.mono(12))
                        .foregroundStyle(Theme.muted)
                }
                VStack(alignment: .leading, spacing: 6) {
                    Text(topic.title)
                        .font(Theme.display(24, .semibold))
                        .foregroundStyle(Theme.text)
                    Text(topic.summary)
                        .font(.system(size: 15))
                        .lineSpacing(3)
                        .foregroundStyle(Theme.body)
                }
                SegmentBar(count: stageTopics.count, filled: done + (inProgress ? 1 : 0)) { i in
                    i < done ? Theme.mint : Theme.accent
                }
                NavigationLink {
                    LessonView(topic: topic, lesson: lesson)
                } label: {
                    HStack(spacing: 8) {
                        Text(inProgress ? "Resume lesson" : "Start lesson")
                        Image(systemName: "arrow.right")
                    }
                }
                .buttonStyle(.primary)
            }
            .card(radius: 22, padding: 20)
        } else {
            VStack(alignment: .leading, spacing: 8) {
                Eyebrow("All caught up", color: Theme.mint)
                Text("Every lesson written so far is done. More content is coming.")
                    .foregroundStyle(Theme.body)
            }
            .card(radius: 22, padding: 20)
        }
    }
}

private struct StatCard: View {
    let value: String
    let suffix: String?
    let label: String
    let symbol: String
    let tint: Color
    let tintBg: Color

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Image(systemName: symbol)
                .font(.system(size: 17, weight: .semibold))
                .foregroundStyle(tint)
                .frame(width: 36, height: 36)
                .background(tintBg, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            VStack(alignment: .leading, spacing: 0) {
                Text("\(Text(value).foregroundStyle(Theme.text))\(Text(suffix ?? "").font(Theme.display(16, .semibold)).foregroundStyle(Theme.faint))")
                    .font(Theme.display(28, .semibold))
                    .monospacedDigit()
                Text(label)
                    .font(.system(size: 13))
                    .foregroundStyle(Theme.muted)
            }
        }
        .card()
    }
}

/// Attempts per day for the last seven days, today highlighted.
private struct WeekChart: View {
    let attempts: [AttemptLog]

    var body: some View {
        let cal = Calendar.current
        let today = cal.startOfDay(for: .now)
        let days: [Date] = (0..<7).reversed().compactMap { cal.date(byAdding: .day, value: -$0, to: today) }
        let counts = days.map { day in attempts.filter { cal.isDate($0.date, inSameDayAs: day) }.count }
        let peak = max(counts.max() ?? 0, 1)

        VStack(alignment: .leading, spacing: 10) {
            Text("This week")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(Theme.muted)
            HStack(alignment: .bottom) {
                ForEach(Array(days.enumerated()), id: \.offset) { i, day in
                    VStack(spacing: 6) {
                        RoundedRectangle(cornerRadius: 6, style: .continuous)
                            .fill(i == 6 ? Theme.accent : (counts[i] > 0 ? Theme.accentBorder : Theme.border))
                            .frame(width: 22, height: max(4, 44 * CGFloat(counts[i]) / CGFloat(peak)))
                        Text(day, format: .dateTime.weekday(.narrow))
                            .font(.system(size: 11))
                            .foregroundStyle(Theme.muted)
                    }
                    .frame(maxWidth: .infinity)
                    .accessibilityElement(children: .ignore)
                    .accessibilityLabel("\(counts[i]) problems on \(day.formatted(.dateTime.weekday(.wide)))")
                }
            }
            .frame(height: 64, alignment: .bottom)
            .card()
        }
    }
}
