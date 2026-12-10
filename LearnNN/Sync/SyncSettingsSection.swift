import SwiftUI

/// Settings → Sync: sign in once per device with email, then progress syncs on its own.
struct SyncSettingsSection: View {
    @Environment(SyncEngine.self) private var sync
    @State private var email = ""
    @State private var password = ""
    @State private var working = false
    @State private var message: String?

    var body: some View {
        Section {
            switch sync.status {
            case .unavailable:
                Label("Sync isn't set up in this build (GoogleService-Info.plist is missing).", systemImage: "icloud.slash")
                    .font(.subheadline)
            case .signedOut:
                signInForm
            default:
                signedIn
            }
        } header: {
            Text("Sync")
        } footer: {
            Text(footer)
        }
        .listRowBackground(Theme.surface)
    }

    private var footer: String {
        switch sync.status {
        case .unavailable: "Progress is saved on this device only."
        case .signedOut: "Sign in with the same email on your iPhone and Mac to sync progress, reviews and feed history. Everything is still saved on the device, so the app works offline."
        default: "Progress is saved on this device and synced to your account. Changes made offline go up when you're back online."
        }
    }

    @ViewBuilder private var signInForm: some View {
        TextField("Email", text: $email)
            .textContentType(.username)
            .autocorrectionDisabled()
            #if os(iOS)
            .textInputAutocapitalization(.never)
            .keyboardType(.emailAddress)
            #endif
        SecureField("Password (6+ characters)", text: $password)
            .textContentType(.password)
        HStack {
            Button("Sign in") { run { try await sync.signIn(email: trimmedEmail, password: password) } }
                .buttonStyle(.borderedProminent)
                .tint(Theme.accent)
            Button("Create account") { run { try await sync.createAccount(email: trimmedEmail, password: password) } }
            Spacer()
            if working { ProgressView().controlSize(.small) }
        }
        .disabled(working || trimmedEmail.isEmpty || password.count < 6)
        Button("Forgot password") {
            run {
                try await sync.sendPasswordReset(email: trimmedEmail)
                message = "Reset link sent to \(trimmedEmail)."
            }
        }
        .font(.footnote)
        .disabled(working || trimmedEmail.isEmpty)
        if let message {
            Text(message).font(.footnote).foregroundStyle(Theme.muted)
        }
    }

    @ViewBuilder private var signedIn: some View {
        Label(sync.userEmail ?? "Signed in", systemImage: "person.crop.circle")
        HStack {
            statusLabel
            Spacer()
            Button {
                sync.refresh()
            } label: {
                if sync.status == .syncing {
                    ProgressView().controlSize(.small)
                } else {
                    Text("Sync now")
                }
            }
            .disabled(sync.status == .syncing)
        }
        Button("Sign out", role: .destructive) { sync.signOut() }
        if case .waitingForNetwork = sync.status {
            Text("The server didn't answer. Changes are kept on this device and go up once it connects.")
                .font(.footnote).foregroundStyle(Theme.muted)
        }
    }

    @ViewBuilder private var statusLabel: some View {
        switch sync.status {
        case .syncing:
            Label("Syncing…", systemImage: "arrow.triangle.2.circlepath")
        case .upToDate(let date):
            Label { Text("Synced \(Text(date, style: .relative)) ago") } icon: { Image(systemName: "checkmark.icloud") }
                .foregroundStyle(Theme.mint)
        case .waitingForNetwork:
            Label("Waiting for network", systemImage: "icloud.slash")
                .foregroundStyle(Theme.muted)
        case .failed(let error):
            Label(error, systemImage: "exclamationmark.icloud")
                .foregroundStyle(.orange)
                .lineLimit(3)
        default:
            EmptyView()
        }
    }

    private var trimmedEmail: String { email.trimmingCharacters(in: .whitespacesAndNewlines) }

    private func run(_ action: @escaping () async throws -> Void) {
        working = true
        message = nil
        Task {
            defer { working = false }
            do {
                try await action()
                password = ""
            } catch {
                message = error.localizedDescription
                ErrorReporter.shared.report(error, area: "Sign in", show: false)
            }
        }
    }
}
