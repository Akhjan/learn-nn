import SwiftUI
import WidgetKit

@main
struct LearnNNWidgets: WidgetBundle {
    var body: some Widget {
        ProgressWebWidget()
    }
}

struct ProgressEntry: TimelineEntry {
    let date: Date
    /// nil until the app has run once and written its first snapshot.
    let snapshot: ProgressSnapshot?
}

/// The app reloads the widget whenever progress changes, so one entry is enough.
struct ProgressProvider: TimelineProvider {
    func placeholder(in context: Context) -> ProgressEntry {
        ProgressEntry(date: .now, snapshot: .preview)
    }

    func getSnapshot(in context: Context, completion: @escaping (ProgressEntry) -> Void) {
        completion(ProgressEntry(date: .now, snapshot: SnapshotStore.load() ?? (context.isPreview ? .preview : nil)))
    }

    func getTimeline(in context: Context, completion: @escaping (Timeline<ProgressEntry>) -> Void) {
        completion(Timeline(entries: [ProgressEntry(date: .now, snapshot: SnapshotStore.load())], policy: .never))
    }
}

struct ProgressWebWidget: Widget {
    var body: some WidgetConfiguration {
        StaticConfiguration(kind: SnapshotStore.widgetKind, provider: ProgressProvider()) { entry in
            ProgressWidgetView(entry: entry)
                .containerBackground(for: .widget) { WebColors.ink }
        }
        .configurationDisplayName("Your web")
        .description("The Map's spider web, filling in as you master topics.")
        .supportedFamilies(Self.families)
    }

    private static var families: [WidgetFamily] {
        #if os(iOS)
        [.systemSmall, .systemMedium, .accessoryCircular, .accessoryRectangular]
        #else
        [.systemSmall, .systemMedium]
        #endif
    }
}

struct ProgressWidgetView: View {
    let entry: ProgressEntry
    @Environment(\.widgetFamily) private var family

    var body: some View {
        if let s = entry.snapshot {
            switch family {
            #if os(iOS)
            case .accessoryCircular: circular(s)
            case .accessoryRectangular: rectangular(s)
            #endif
            case .systemMedium: medium(s)
            default: small(s)
            }
        } else {
            empty
        }
    }

    private func small(_ s: ProgressSnapshot) -> some View {
        MiniWebView(snapshot: s)
            .overlay(alignment: .bottomTrailing) { count(s, size: 13) }
            .padding(-4)
    }

    private func medium(_ s: ProgressSnapshot) -> some View {
        HStack(spacing: 14) {
            MiniWebView(snapshot: s)
                .aspectRatio(1, contentMode: .fit)
                .padding(-4)
            VStack(alignment: .leading, spacing: 4) {
                Text(s.finished ? "All stages" : "Stage \(s.stage) of \(s.stageCount)")
                    .font(.system(size: 11, weight: .semibold))
                    .textCase(.uppercase)
                    .tracking(0.6)
                    .foregroundStyle(WebColors.muted)
                Text(s.stageTitle)
                    .font(.system(size: 17, weight: .bold, design: .rounded))
                    .foregroundStyle(WebColors.text)
                    .lineLimit(2)
                    .minimumScaleFactor(0.8)
                if let focus = s.focusTitle {
                    Text("Next: \(focus)")
                        .font(.system(size: 12))
                        .foregroundStyle(WebColors.accentText)
                        .lineLimit(2)
                }
                Spacer(minLength: 0)
                count(s, size: 15)
                ProgressView(value: Double(s.mastered), total: Double(max(s.total, 1)))
                    .tint(WebColors.mint)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func count(_ s: ProgressSnapshot, size: CGFloat) -> some View {
        Text("\(Text("\(s.mastered)").foregroundStyle(WebColors.text))\(Text("/\(s.total)").foregroundStyle(WebColors.muted))")
            .font(.system(size: size, weight: .semibold, design: .rounded))
            .monospacedDigit()
    }

    #if os(iOS)
    private func circular(_ s: ProgressSnapshot) -> some View {
        ZStack {
            AccessoryWidgetBackground()
            MiniWebView(snapshot: s, monochrome: true)
                .padding(3)
        }
        .widgetAccentable()
    }

    private func rectangular(_ s: ProgressSnapshot) -> some View {
        HStack(spacing: 8) {
            MiniWebView(snapshot: s, monochrome: true)
                .aspectRatio(1, contentMode: .fit)
            VStack(alignment: .leading, spacing: 1) {
                Text(s.finished ? "Course complete" : "Stage \(s.stage) · \(s.stageTitle)")
                    .font(.system(size: 13, weight: .semibold))
                    .lineLimit(1)
                    .widgetAccentable()
                Text("\(s.mastered) of \(s.total) mastered")
                    .font(.system(size: 12))
                    .lineLimit(1)
                Gauge(value: Double(s.mastered), in: 0...Double(max(s.total, 1))) { EmptyView() }
                    .gaugeStyle(.accessoryLinearCapacity)
            }
        }
    }
    #endif

    private var empty: some View {
        VStack(spacing: 6) {
            Image(systemName: "point.3.connected.trianglepath.dotted")
                .font(.system(size: 22))
                .foregroundStyle(WebColors.accent)
            Text("Open LearnNN to start your web")
                .font(.system(size: 12, weight: .medium))
                .multilineTextAlignment(.center)
                .foregroundStyle(WebColors.muted)
        }
    }
}

#Preview(as: .systemMedium) {
    ProgressWebWidget()
} timeline: {
    ProgressEntry(date: .now, snapshot: .preview)
}
