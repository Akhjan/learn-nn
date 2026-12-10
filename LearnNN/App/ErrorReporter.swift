import Foundation
import Observation
import FirebaseCore
import FirebaseAuth
import FirebaseFirestore
#if canImport(UIKit)
import UIKit
#endif

/// One place every handled error goes. It does three things:
///
///  1. Shows a banner at the top of the app (`ErrorBanner`), unless the screen that hit the
///     error already shows it inline.
///  2. Keeps the last 50 on this device (Settings → Problems), so a dismissed banner isn't lost.
///  3. Writes a report to Firestore at users/{uid}/errorReports/{id} with status "pending"
///     and enough context to debug it later. `content-src/errors.py` lists reports and marks
///     them "testing" or "solved". Signed out, reports wait on the device and go up at the
///     next sign-in; offline, Firestore's cache sends them when the network is back.
///
/// Crashes can't be caught here (the app is gone before it could write), so this covers
/// handled errors only.
@MainActor
@Observable
final class ErrorReporter {
    static let shared = ErrorReporter()

    struct Entry: Codable, Identifiable, Equatable {
        var id: String
        var date: Date
        var area: String
        var message: String
        var detail: String
        var context: [String: String]
        var source: String
        var uploaded: Bool
    }

    /// The banner on screen right now, if any.
    private(set) var banner: Entry?
    /// Newest first.
    private(set) var history: [Entry] = []

    @ObservationIgnored private var authHandle: AuthStateDidChangeListenerHandle?
    @ObservationIgnored private var lastSeen: [String: Date] = [:]
    @ObservationIgnored private var hideTask: Task<Void, Never>?
    private static let historyKey = "errorReporter.history"
    private static let maxHistory = 50

    private init() {
        if let data = UserDefaults.standard.data(forKey: Self.historyKey),
           let saved = try? JSONDecoder().decode([Entry].self, from: data) {
            history = saved
        }
        guard SyncEngine.isConfigured else { return }
        if FirebaseApp.app() == nil { FirebaseApp.configure() }
        authHandle = Auth.auth().addStateDidChangeListener { [weak self] _, user in
            MainActor.assumeIsolated { if user != nil { self?.uploadPending() } }
        }
    }

    /// Records an error. `area` is a short name for what failed ("Sync", "Content update",
    /// "Tutor"); `context` is anything that helps reproduce it. Set `show` to false when the
    /// screen already displays the message itself.
    func report(_ error: Error, area: String, context: [String: String] = [:], show: Bool = true,
                file: String = #fileID, line: Int = #line, function: String = #function) {
        report(message: error.localizedDescription, detail: Self.describe(error), area: area,
               context: context, show: show, file: file, line: line, function: function)
    }

    func report(message: String, detail: String? = nil, area: String, context: [String: String] = [:],
                show: Bool = true, file: String = #fileID, line: Int = #line, function: String = #function) {
        print("[\(area)] \(message)\(detail.map { " — \($0)" } ?? "")")
        // The same failure often repeats (a listener retrying, a save on every tap): one
        // report a minute is enough.
        let dedupKey = "\(area)|\(message)"
        if let last = lastSeen[dedupKey], Date.now.timeIntervalSince(last) < 60 { return }
        lastSeen[dedupKey] = .now

        let entry = Entry(id: UUID().uuidString, date: .now, area: area, message: message,
                          detail: detail ?? message, context: context,
                          source: "\(file):\(line) \(function)", uploaded: false)
        history.insert(entry, at: 0)
        if history.count > Self.maxHistory { history.removeLast(history.count - Self.maxHistory) }
        persist()
        if show { present(entry) }
        upload(entry)
    }

    func dismissBanner() {
        hideTask?.cancel()
        banner = nil
    }

    func clearHistory() {
        history.removeAll { $0.uploaded }
        persist()
    }

    // MARK: Banner

    private func present(_ entry: Entry) {
        banner = entry
        hideTask?.cancel()
        // Long enough to read twice; it's also kept in Settings → Problems.
        hideTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(10))
            guard !Task.isCancelled, self?.banner?.id == entry.id else { return }
            self?.banner = nil
        }
    }

    // MARK: Firestore

    private func uploadPending() {
        for entry in history.reversed() where !entry.uploaded { upload(entry) }
    }

    private func upload(_ entry: Entry) {
        guard SyncEngine.isConfigured, let user = Auth.auth().currentUser else { return }
        let doc = Firestore.firestore().collection("users").document(user.uid)
            .collection("errorReports").document(entry.id)
        var data: [String: Any] = [
            "status": "pending",
            "area": entry.area,
            "message": entry.message,
            "detail": entry.detail,
            "context": entry.context,
            "source": entry.source,
            "createdAtMs": Int64(entry.date.timeIntervalSince1970 * 1000),
            "reportedAt": FieldValue.serverTimestamp(),
        ]
        Self.deviceInfo.forEach { data[$0.key] = $0.value }
        // The completion only runs once the server has it; offline it waits in the cache.
        doc.setData(data) { [weak self] error in
            MainActor.assumeIsolated {
                guard let self else { return }
                if let error {
                    print("Couldn't upload error report \(entry.id): \(error)")
                    return
                }
                if let i = self.history.firstIndex(where: { $0.id == entry.id }) {
                    self.history[i].uploaded = true
                    self.persist()
                }
            }
        }
    }

    private func persist() {
        if let data = try? JSONEncoder().encode(history) {
            UserDefaults.standard.set(data, forKey: Self.historyKey)
        }
    }

    // MARK: Context

    /// Full error chain: type, domain, code and any underlying errors.
    static func describe(_ error: Error) -> String {
        var parts: [String] = []
        var current: Error? = error
        var depth = 0
        while let e = current, depth < 4 {
            let ns = e as NSError
            parts.append("\(type(of: e)) \(ns.domain)#\(ns.code): \(String(describing: e))")
            current = ns.userInfo[NSUnderlyingErrorKey] as? Error
            depth += 1
        }
        return parts.joined(separator: "\n  caused by ")
    }

    private static let deviceInfo: [String: String] = {
        let info = Bundle.main.infoDictionary ?? [:]
        var system = utsname()
        uname(&system)
        let machine = withUnsafeBytes(of: &system.machine) { raw in
            String(decoding: raw.prefix(while: { $0 != 0 }), as: UTF8.self)
        }
        #if os(macOS)
        let platform = "macOS"
        #else
        let platform = UIDevice.current.userInterfaceIdiom == .pad ? "iPadOS" : "iOS"
        #endif
        return [
            "appVersion": info["CFBundleShortVersionString"] as? String ?? "?",
            "build": info["CFBundleVersion"] as? String ?? "?",
            "platform": platform,
            "os": ProcessInfo.processInfo.operatingSystemVersionString,
            "device": machine,
        ]
    }()
}
