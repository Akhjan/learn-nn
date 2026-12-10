import SwiftUI

enum SettingsKeys {
    static let desiredRetentionKey = "desiredRetention"
    static var desiredRetention: Double {
        let v = UserDefaults.standard.double(forKey: desiredRetentionKey)
        return v == 0 ? 0.9 : v
    }
}

struct SettingsView: View {
    @State private var apiKey = KeychainStore.read() ?? ""
    @State private var saved = false
    @AppStorage(ClaudeTutor.modelDefaultsKey) private var model = ClaudeTutor.defaultModel
    @AppStorage(SettingsKeys.desiredRetentionKey) private var retention = 0.9
    @AppStorage(FeedAI.enabledKey) private var feedAICards = false
    @AppStorage(StageIcon.followKey) private var iconFollowsProgress = true

    var body: some View {
        Form {
            Section {
                SecureField("Anthropic API key", text: $apiKey)
                    .autocorrectionDisabled()
                HStack {
                    Button("Save key") {
                        saved = KeychainStore.save(apiKey.trimmingCharacters(in: .whitespacesAndNewlines))
                    }
                    if saved { Image(systemName: "checkmark").foregroundStyle(Theme.mint) }
                    Spacer()
                    if !apiKey.isEmpty {
                        Button("Remove", role: .destructive) {
                            KeychainStore.delete(); apiKey = ""; saved = false
                        }
                    }
                }
                TextField("Model", text: $model)
                    .autocorrectionDisabled()
                    .font(.body.monospaced())
            } header: {
                Text("AI tutor (hints only)")
            } footer: {
                Text("The key stays in this device's Keychain. Get one at console.anthropic.com. Without a key, lessons use built-in hints and rubric self-checks.")
            }
            .listRowBackground(Theme.surface)

            Section {
                VStack(alignment: .leading) {
                    Text("Target recall: \(Int(retention * 100))%")
                    Slider(value: $retention, in: 0.8...0.95, step: 0.01).tint(Theme.accent)
                }
            } header: {
                Text("Spaced repetition (FSRS)")
            } footer: {
                Text("Higher means more frequent reviews. 90% is the usual sweet spot.")
            }
            .listRowBackground(Theme.surface)

            Section {
                Toggle("Fresh AI cards in the feed", isOn: $feedAICards).tint(Theme.accent)
            } header: {
                Text("Feed")
            } footer: {
                Text("When you've seen most built-in cards for your current topic, the tutor writes about 8 new ones from that lesson. Uses your API key, at most one batch per topic every 12 hours.")
            }
            .listRowBackground(Theme.surface)

            Section {
                Toggle("Icon grows with each stage", isOn: $iconFollowsProgress).tint(Theme.accent)
            } header: {
                Text("App icon")
            } footer: {
                #if os(macOS)
                Text("Each stage weaves more of the web into the icon. On the Mac the Dock icon changes while LearnNN is open. The progress widget is in the widget gallery.")
                #else
                Text("Each stage weaves more of the web into the icon. iOS shows a short notice when it changes. Add the progress widget from your Home Screen or Lock Screen.")
                #endif
            }
            .listRowBackground(Theme.surface)

            SyncSettingsSection()

            ContentSettingsSection()

            Section {
                NavigationLink {
                    ProblemsView()
                } label: {
                    LabeledContent("Problems", value: "\(ErrorReporter.shared.history.count)")
                }
            } footer: {
                Text("Errors from this device. Each one is also sent to your account as a pending report so it can be looked into.")
            }
            .listRowBackground(Theme.surface)
        }
        .formStyle(.grouped)
        .themedList()
        .navigationTitle("Settings")
    }
}
