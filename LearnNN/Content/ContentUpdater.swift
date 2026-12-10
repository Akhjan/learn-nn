import Foundation
import Observation
import FirebaseCore
import FirebaseAuth
import FirebaseFirestore

/// Pulls published content from Firestore so lessons, the curriculum and feed cards can
/// change without a new build. `content-src/publish.py` writes:
///
///   content/manifest               { version, publishedAtMs, files: { name: { hash, kind } } }
///   content/manifest/files/<name>  { name, kind, hash, json }   json is the file as a string
///
/// On launch and on sign-in the app reads the manifest, downloads only the files whose hash
/// changed, checks each one decodes with this build's models, and only then swaps them in.
/// Anything that fails leaves the previous content in place. Content is readable by any
/// signed-in user, so signed out (or without a Firebase config) the app keeps what it has.
@MainActor
@Observable
final class ContentUpdater {
    enum Status: Equatable {
        case unavailable            // no Firebase config in this build
        case signedOut
        case checking
        case upToDate
        case failed(String)
    }

    private(set) var status: Status = .unavailable
    /// Version of the published content in use, or nil when the app runs on bundled content.
    private(set) var version: Int?
    private(set) var lastChecked: Date?

    @ObservationIgnored private let content: ContentStore
    @ObservationIgnored private let cache: ContentCache
    @ObservationIgnored private var authHandle: AuthStateDidChangeListenerHandle?
    @ObservationIgnored private var checking = false

    init(content: ContentStore, cache: ContentCache = .shared) {
        self.content = content
        self.cache = cache
        version = cache.manifest()?.version
        guard SyncEngine.isConfigured else { return }
        if FirebaseApp.app() == nil { FirebaseApp.configure() }
        status = .signedOut
        authHandle = Auth.auth().addStateDidChangeListener { [weak self] _, user in
            MainActor.assumeIsolated {
                guard let self else { return }
                if user == nil { self.status = .signedOut } else { Task { await self.check() } }
            }
        }
    }

    /// Checks for newly published content and applies it.
    func check() async {
        guard SyncEngine.isConfigured, Auth.auth().currentUser != nil, !checking else { return }
        checking = true
        status = .checking
        defer { checking = false; lastChecked = .now }
        do {
            let changed = try await update()
            if changed { reloadContent() }
            version = cache.manifest()?.version
            status = .upToDate
        } catch {
            status = .failed(error.localizedDescription)
            ErrorReporter.shared.report(error, area: "Content update",
                                        context: ["localVersion": "\(cache.manifest()?.version ?? 0)"])
        }
    }

    /// Drops downloaded content and goes back to what the app bundles.
    func useBundledContent() {
        cache.clear()
        version = nil
        reloadContent()
    }

    private func reloadContent() {
        content.reload(cache: cache)
        FeedLibrary.reload(cache: cache)
    }

    /// Returns whether anything changed.
    private func update() async throws -> Bool {
        let root = Firestore.firestore().collection("content").document("manifest")
        let snap = try await root.getDocument(source: .server)
        guard snap.exists, let remote = Self.parseManifest(snap.data() ?? [:]) else {
            return false   // nothing published yet
        }
        let local = cache.manifest()
        if local == remote { return false }

        for (name, entry) in remote.files.sorted(by: { $0.key < $1.key }) where !cache.has(name, entry) {
            let doc = try await root.collection("files").document(name).getDocument(source: .server)
            guard let json = doc.data()?["json"] as? String else {
                throw UpdateError("\(name) is missing from the published content")
            }
            let data = Data(json.utf8)
            guard ContentCache.hash(data) == entry.hash else {
                throw UpdateError("\(name) doesn't match its hash; publish again")
            }
            try Self.validate(data, kind: entry.kind, name: name)
            try cache.store(data, name: name, entry: entry)
        }
        try cache.commit(remote)
        return true
    }

    private static func validate(_ data: Data, kind: ContentManifest.Kind, name: String) throws {
        let decoder = JSONDecoder()
        do {
            switch kind {
            case .curriculum: _ = try decoder.decode(Curriculum.self, from: data)
            case .lesson: _ = try decoder.decode(Lesson.self, from: data)
            case .feed: _ = try decoder.decode(FeedFile.self, from: data)
            }
        } catch {
            throw UpdateError("\(name) doesn't fit this app version: \(error)")
        }
    }

    private static func parseManifest(_ data: [String: Any]) -> ContentManifest? {
        guard let version = (data["version"] as? NSNumber)?.intValue,
              let files = data["files"] as? [String: Any] else { return nil }
        var entries: [String: ContentManifest.Entry] = [:]
        for (name, value) in files {
            guard let dict = value as? [String: Any],
                  let hash = dict["hash"] as? String,
                  let kind = (dict["kind"] as? String).flatMap(ContentManifest.Kind.init) else { continue }
            entries[name] = .init(hash: hash, kind: kind)
        }
        let published = (data["publishedAtMs"] as? NSNumber)?.int64Value ?? 0
        return ContentManifest(version: version, publishedAtMs: published, files: entries)
    }

    struct UpdateError: LocalizedError {
        let message: String
        init(_ message: String) { self.message = message }
        var errorDescription: String? { message }
    }
}
