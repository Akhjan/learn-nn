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

            Section("Sync") {
                Label("Progress syncs through your iCloud account (CloudKit) when signed in.", systemImage: "icloud")
                    .font(.subheadline)
            }
            .listRowBackground(Theme.surface)
        }
        .formStyle(.grouped)
        .themedList()
        .navigationTitle("Settings")
    }
}
