import SwiftUI
import SwiftData
import WidgetKit
#if os(iOS)
import UIKit
#elseif os(macOS)
import AppKit
#endif

/// Keeps the things outside the app in step with study progress: the widget's copy of
/// the web, and the app icon, which grows a stage at a time.
struct ProgressMirror: ViewModifier {
    @Environment(ContentStore.self) private var content
    @Query private var progress: [TopicProgress]
    @AppStorage(StageIcon.followKey) private var iconFollowsProgress = true
    @Environment(\.scenePhase) private var scenePhase

    func body(content view: Content) -> some View {
        view.task(id: signature) { update() }
    }

    /// Changes whenever a topic's status changes (locally or from sync), the icon setting
    /// flips, or the app comes to the front (iOS only changes the icon while it's active).
    private var signature: String {
        progress.map { $0.topicID + "=" + $0.statusRaw }.sorted().joined(separator: ",")
            + "|\(iconFollowsProgress)|\(scenePhase == .active)"
    }

    private func update() {
        let graph = MapGraph(content: content, progress: progress.byTopic)
        let snapshot = ProgressSnapshot(graph: graph, content: content, progress: progress.byTopic)
        if SnapshotStore.save(snapshot) {
            WidgetCenter.shared.reloadTimelines(ofKind: SnapshotStore.widgetKind)
        }
        let started = progress.contains { $0.status == .inProgress || $0.status == .mastered }
        StageIcon.apply(stage: snapshot.stage, stageCount: snapshot.stageCount,
                        enabled: iconFollowsProgress && started)
    }
}

extension ProgressSnapshot {
    init(graph: MapGraph, content: ContentStore, progress: [String: TopicProgress]) {
        let index = Dictionary(graph.nodes.enumerated().map { ($1.id, $0) }, uniquingKeysWith: { a, _ in a })
        nodes = graph.nodes.map { n in
            let s: State = switch n.state {
            case .done: .done
            case .now: .now
            case .ready: .ready
            case .locked: .locked
            }
            return Node(ring: n.ring, angle: n.angle, lift: Double(n.lift), state: s)
        }
        edges = graph.edges.compactMap { e in
            let from = e.from == MapGraph.startID ? -1 : index[e.from]
            guard let from, let to = index[e.to] else { return nil }
            return Edge(from: from, to: to)
        }
        mastered = graph.masteredCount

        // The current stage is the first one not finished; a stage with no lessons yet
        // counts as unfinished, so the icon never runs ahead of the course.
        let stages = content.curriculum.stages.sorted { $0.number < $1.number }
        stageCount = stages.count
        let current = stages.firstIndex { stage in
            let topics = graph.nodes.filter { $0.stage.id == stage.id && $0.topic != nil }
            return topics.isEmpty || topics.contains { $0.state != .done }
        }
        stage = (current ?? stages.count) + 1
        stageTitle = current.map { stages[$0].title } ?? "Course complete"
        focusTitle = content.nextTopic(progress: progress)?.title
    }
}

/// Alternate app icons, one per stage (AppIcon-Stage1 … AppIcon-Stage11, then
/// AppIcon-Complete), rendered by Design/AppIcon/render_stages.sh.
enum StageIcon {
    static let followKey = "iconFollowsProgress"

    static func name(stage: Int, stageCount: Int) -> String {
        stage > stageCount ? "AppIcon-Complete" : "AppIcon-Stage\(max(stage, 1))"
    }

    /// Switches the icon when the stage changes. With `enabled` false it goes back to
    /// the main icon. iOS shows a short notice each time the icon changes; on the Mac
    /// only the running app's Dock icon changes, because a signed app can't rewrite its
    /// own bundle icon.
    static func apply(stage: Int, stageCount: Int, enabled: Bool) {
        let desired: String? = enabled ? name(stage: stage, stageCount: stageCount) : nil
        #if os(iOS)
        let app = UIApplication.shared
        guard app.supportsAlternateIcons, app.alternateIconName != desired,
              app.applicationState == .active else { return }
        app.setAlternateIconName(desired) { error in
            if let error {
                Task { @MainActor in
                    ErrorReporter.shared.report(error, area: "App icon", context: ["icon": desired ?? "default"],
                                                show: false)
                }
            }
        }
        #elseif os(macOS)
        NSApplication.shared.applicationIconImage = desired.flatMap { NSImage(named: $0) }
        #endif
    }
}
