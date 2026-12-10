import SwiftUI
import SwiftData

@main
struct LearnNNApp: App {
    @State private var content = ContentStore.loadFromBundle()
    @State private var sync: SyncEngine
    let container: ModelContainer

    init() {
        let container = Persistence.makeContainer()
        self.container = container
        _sync = State(initialValue: SyncEngine(container: container))
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(content)
                .environment(sync)
        }
        .modelContainer(container)
    }
}
