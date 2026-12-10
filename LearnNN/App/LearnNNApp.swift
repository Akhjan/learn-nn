import SwiftUI
import SwiftData

@main
struct LearnNNApp: App {
    @State private var content: ContentStore
    @State private var sync: SyncEngine
    @State private var contentUpdater: ContentUpdater
    let container: ModelContainer

    init() {
        let container = Persistence.makeContainer()
        self.container = container
        let content = ContentStore.load()
        _content = State(initialValue: content)
        _sync = State(initialValue: SyncEngine(container: container))
        _contentUpdater = State(initialValue: ContentUpdater(content: content))
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(content)
                .environment(sync)
                .environment(contentUpdater)
                .errorBanner()
        }
        .modelContainer(container)
    }
}
