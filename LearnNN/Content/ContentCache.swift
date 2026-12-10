import Foundation
import CryptoKit

/// Published content (curriculum, lessons, feed files) downloaded from Firestore and kept
/// on disk so it works offline. The JSON bundled in the app is the fallback: a file is read
/// from here only when the last complete download listed it.
///
/// Layout under Application Support/RemoteContent:
///   manifest.json             the manifest of the last complete download
///   files/<name>-<hash>.json  one file per manifest entry
/// Files are named by hash and the manifest is written last, so a download that stops
/// halfway never leaves the app reading a mix of old and new files.
struct ContentManifest: Codable, Equatable {
    struct Entry: Codable, Equatable {
        var hash: String
        var kind: Kind
    }

    enum Kind: String, Codable {
        case curriculum, lesson, feed
    }

    var version: Int
    var publishedAtMs: Int64
    var files: [String: Entry]

    var feedNames: [String] {
        files.filter { $0.value.kind == .feed }.map(\.key).sorted()
    }
}

final class ContentCache: @unchecked Sendable {
    static let shared = ContentCache()

    private let root: URL
    private let fm = FileManager.default
    private let lock = NSLock()

    init(root: URL? = nil) {
        self.root = root ?? URL.applicationSupportDirectory.appending(path: "RemoteContent", directoryHint: .isDirectory)
    }

    private var manifestURL: URL { root.appending(path: "manifest.json") }
    private var filesDir: URL { root.appending(path: "files", directoryHint: .isDirectory) }

    private func fileURL(_ name: String, _ entry: ContentManifest.Entry) -> URL {
        filesDir.appending(path: "\(name)-\(entry.hash.prefix(16)).json")
    }

    /// The manifest of the last complete download, or nil if nothing was ever downloaded.
    func manifest() -> ContentManifest? {
        lock.lock(); defer { lock.unlock() }
        guard let data = try? Data(contentsOf: manifestURL) else { return nil }
        return try? JSONDecoder().decode(ContentManifest.self, from: data)
    }

    /// The cached JSON for `name`, if the current manifest lists it and the file is intact.
    func data(named name: String, manifest: ContentManifest? = nil) -> Data? {
        guard let m = manifest ?? self.manifest(), let entry = m.files[name] else { return nil }
        guard let data = try? Data(contentsOf: fileURL(name, entry)), Self.hash(data) == entry.hash else { return nil }
        return data
    }

    /// Whether the file for this entry is already on disk.
    func has(_ name: String, _ entry: ContentManifest.Entry) -> Bool {
        fm.fileExists(atPath: fileURL(name, entry).path)
    }

    func store(_ data: Data, name: String, entry: ContentManifest.Entry) throws {
        try fm.createDirectory(at: filesDir, withIntermediateDirectories: true)
        try data.write(to: fileURL(name, entry), options: .atomic)
    }

    /// Makes `manifest` current and deletes files it no longer lists.
    func commit(_ manifest: ContentManifest) throws {
        lock.lock(); defer { lock.unlock() }
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        try JSONEncoder().encode(manifest).write(to: manifestURL, options: .atomic)
        let keep = Set(manifest.files.map { fileURL($0.key, $0.value).lastPathComponent })
        for url in (try? fm.contentsOfDirectory(at: filesDir, includingPropertiesForKeys: nil)) ?? []
        where !keep.contains(url.lastPathComponent) {
            try? fm.removeItem(at: url)
        }
    }

    /// Forgets every download; the app goes back to the bundled content.
    func clear() {
        lock.lock(); defer { lock.unlock() }
        try? fm.removeItem(at: root)
    }

    static func hash(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}
