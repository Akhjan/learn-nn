import SwiftUI

/// Settings → Content: which lesson and card content is in use, and a manual update check.
struct ContentSettingsSection: View {
    @Environment(ContentUpdater.self) private var updater

    var body: some View {
        Section {
            HStack {
                Label(versionText, systemImage: "books.vertical")
                Spacer()
                if updater.status == .checking {
                    ProgressView().controlSize(.small)
                } else if canCheck {
                    Button("Check for updates") { Task { await updater.check() } }
                }
            }
            if case .failed(let error) = updater.status {
                Label(error, systemImage: "exclamationmark.triangle")
                    .font(.footnote)
                    .foregroundStyle(.orange)
                    .lineLimit(4)
            }
            if updater.version != nil {
                Button("Use built-in content") { updater.useBundledContent() }
                    .font(.footnote)
            }
        } header: {
            Text("Lessons and cards")
        } footer: {
            Text(footer)
        }
        .listRowBackground(Theme.surface)
    }

    private var canCheck: Bool {
        switch updater.status {
        case .unavailable, .signedOut: false
        default: true
        }
    }

    private var versionText: String {
        if let v = updater.version { "Published version \(v)" } else { "Built-in content" }
    }

    private var footer: String {
        switch updater.status {
        case .unavailable: "This build has no Firebase config, so it uses the lessons that came with the app."
        case .signedOut: "Sign in above to get new and corrected lessons without updating the app."
        default:
            if let date = updater.lastChecked {
                "New lessons and cards download on launch and are kept for offline use. Last checked \(date.formatted(date: .omitted, time: .shortened))."
            } else {
                "New lessons and cards download on launch and are kept for offline use."
            }
        }
    }
}
