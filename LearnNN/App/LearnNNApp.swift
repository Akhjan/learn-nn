import SwiftUI
import SwiftData

@main
struct LearnNNApp: App {
    @State private var content = ContentStore.loadFromBundle()
    let container = Persistence.makeContainer()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(content)
        }
        .modelContainer(container)
    }
}
