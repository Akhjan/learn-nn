import SwiftUI
import SwiftData

struct RootView: View {
    @Environment(SyncEngine.self) private var sync
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        TabView {
            Tab("Today", systemImage: "sun.max") { NavigationStack { TodayView() } }
            Tab("Feed", systemImage: "rectangle.portrait.on.rectangle.portrait.angled") { NavigationStack { FeedView() } }
            Tab("Map", systemImage: "point.3.connected.trianglepath.dotted") { NavigationStack { ProgressMapView() } }
            Tab("Review", systemImage: "arrow.trianglehead.2.clockwise.rotate.90") { NavigationStack { ReviewHomeView() } }
            Tab("Settings", systemImage: "gearshape") { NavigationStack { SettingsView() } }
        }
        .tint(Theme.accent)
        .preferredColorScheme(.dark)
        .background(Theme.ink.ignoresSafeArea())
        .task { PyodideRunner.shared.preload() }
        .modifier(ProgressMirror())
        .onChange(of: scenePhase) { _, phase in
            if phase != .active { sync.syncNow() }
        }
    }
}

/// Shared lookup from topicID to its progress record.
extension Array where Element == TopicProgress {
    var byTopic: [String: TopicProgress] {
        Dictionary(map { ($0.topicID, $0) }, uniquingKeysWith: { a, _ in a })
    }
}
