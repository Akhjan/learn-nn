import SwiftUI

/// Slides an error banner down from the top of the window whenever `ErrorReporter` shows one.
/// Tap it for the full detail; swipe it up or tap × to dismiss. It hides on its own after a
/// few seconds, and every error stays listed in Settings → Problems.
struct ErrorBannerHost: ViewModifier {
    @State private var reporter = ErrorReporter.shared
    @State private var expanded = false

    func body(content: Content) -> some View {
        content.overlay(alignment: .top) {
            if let entry = reporter.banner {
                banner(entry)
                    .id(entry.id)
                    .transition(.move(edge: .top).combined(with: .opacity))
                    .onDisappear { expanded = false }
            }
        }
        .animation(.spring(duration: 0.35), value: reporter.banner?.id)
    }

    private func banner(_ entry: ErrorReporter.Entry) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(Theme.amber)
                .padding(.top, 2)
            VStack(alignment: .leading, spacing: 3) {
                Text("\(entry.area) failed").font(.subheadline.weight(.semibold)).foregroundStyle(Theme.text)
                Text(entry.message).font(.footnote).foregroundStyle(Theme.body)
                    .lineLimit(expanded ? nil : 3)
                if expanded {
                    Text(entry.detail).font(.caption2.monospaced()).foregroundStyle(Theme.muted)
                        .textSelection(.enabled)
                    Text("Saved as a pending report.").font(.caption2).foregroundStyle(Theme.faint)
                }
            }
            Spacer(minLength: 0)
            Button {
                reporter.dismissBanner()
            } label: {
                Image(systemName: "xmark").font(.footnote.weight(.semibold)).foregroundStyle(Theme.muted)
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Dismiss")
        }
        .padding(12)
        .frame(maxWidth: 520)
        .background(Theme.raised, in: RoundedRectangle(cornerRadius: 14))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(Theme.amberBorder))
        .shadow(color: .black.opacity(0.4), radius: 12, y: 4)
        .padding(.horizontal, 12)
        .padding(.top, 6)
        .contentShape(Rectangle())
        .onTapGesture { withAnimation { expanded.toggle() } }
        .gesture(DragGesture(minimumDistance: 10).onEnded { value in
            if value.translation.height < -20 { reporter.dismissBanner() }
        })
    }
}

extension View {
    func errorBanner() -> some View { modifier(ErrorBannerHost()) }
}

/// Settings → Problems: every error from this device, newest first, and whether its report
/// reached Firestore.
struct ProblemsView: View {
    @State private var reporter = ErrorReporter.shared

    var body: some View {
        List {
            if reporter.history.isEmpty {
                Text("No errors so far.").foregroundStyle(Theme.muted)
                    .listRowBackground(Theme.surface)
            }
            ForEach(reporter.history) { entry in
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text(entry.area).font(.subheadline.weight(.semibold))
                        Spacer()
                        Text(entry.date.formatted(date: .abbreviated, time: .shortened))
                            .font(.caption).foregroundStyle(Theme.muted)
                    }
                    Text(entry.message).font(.footnote).foregroundStyle(Theme.body)
                    Text(entry.detail).font(.caption2.monospaced()).foregroundStyle(Theme.faint)
                        .lineLimit(4).textSelection(.enabled)
                    Label(entry.uploaded ? "Reported" : "Waiting to upload",
                          systemImage: entry.uploaded ? "checkmark.icloud" : "icloud.and.arrow.up")
                        .font(.caption2)
                        .foregroundStyle(entry.uploaded ? Theme.mint : Theme.muted)
                }
                .padding(.vertical, 2)
                .listRowBackground(Theme.surface)
            }
        }
        .scrollContentBackground(.hidden)
        .background(Theme.ink)
        .navigationTitle("Problems")
        .toolbar {
            if reporter.history.contains(where: \.uploaded) {
                Button("Clear reported") { reporter.clearHistory() }
            }
        }
    }
}
