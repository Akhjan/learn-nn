import Foundation
import Observation
import SwiftData
import FirebaseCore
import FirebaseAuth
import FirebaseFirestore
#if canImport(UIKit)
import UIKit
#elseif canImport(AppKit)
import AppKit
#endif

/// Syncs study progress between devices through Firestore, on top of the local
/// SwiftData store. The local store stays the source the app reads from; sync only
/// copies records in and out. Signed out, or without GoogleService-Info.plist in
/// the bundle, the app works exactly as before, local only.
///
/// How it works: one live listener per collection under users/{uid}/. Incoming
/// records are merged into the local copy (see SyncRecords.swift for the rules).
/// After any local save, every local record is compared with the last copy seen
/// on the server and only the ones that differ are written. Firestore's offline
/// cache queues writes made without a network.
///
/// "Synced" means every listener has heard from the server (not just the local cache)
/// and every write has been acknowledged. "Sync now" and coming back to the app restart
/// the listeners, so a connection that went quiet in the background can't leave the app
/// showing stale progress. Every failure goes to `ErrorReporter`.
@MainActor
@Observable
final class SyncEngine {
    enum Status: Equatable {
        case unavailable          // no Firebase config in this build
        case signedOut
        case syncing
        case upToDate(Date)
        case waitingForNetwork
        case failed(String)
    }

    private(set) var status: Status = .unavailable
    private(set) var userEmail: String?

    @ObservationIgnored private let context: ModelContext
    @ObservationIgnored private var channels: [AnySyncChannel] = []
    @ObservationIgnored private var authHandle: AuthStateDidChangeListenerHandle?
    @ObservationIgnored private var saveObserver: NSObjectProtocol?
    @ObservationIgnored private var activeObserver: NSObjectProtocol?
    @ObservationIgnored private var refreshTimeout: Task<Void, Never>?
    @ObservationIgnored private var lastConfirmed: Date?
    @ObservationIgnored private var pushTask: Task<Void, Never>?
    @ObservationIgnored private var pendingCommits = 0
    @ObservationIgnored private var applyingRemote = false

    /// Whether this build carries a Firebase config (the plist is kept out of git).
    static var isConfigured: Bool {
        Bundle.main.path(forResource: "GoogleService-Info", ofType: "plist") != nil
    }

    init(container: ModelContainer) {
        context = container.mainContext
        guard Self.isConfigured else { return }
        if FirebaseApp.app() == nil { FirebaseApp.configure() }
        status = .signedOut
        authHandle = Auth.auth().addStateDidChangeListener { [weak self] _, user in
            MainActor.assumeIsolated { self?.userChanged(user) }
        }
        saveObserver = NotificationCenter.default.addObserver(forName: ModelContext.didSave, object: nil,
                                                              queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.localDidSave() }
        }
        #if canImport(UIKit)
        let becameActive = UIApplication.didBecomeActiveNotification
        #else
        let becameActive = NSApplication.didBecomeActiveNotification
        #endif
        activeObserver = NotificationCenter.default.addObserver(forName: becameActive, object: nil,
                                                                queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.appBecameActive() }
        }
    }

    // MARK: Account

    func signIn(email: String, password: String) async throws {
        try await Auth.auth().signIn(withEmail: email, password: password)
    }

    func createAccount(email: String, password: String) async throws {
        try await Auth.auth().createUser(withEmail: email, password: password)
    }

    func sendPasswordReset(email: String) async throws {
        try await Auth.auth().sendPasswordReset(withEmail: email)
    }

    func signOut() {
        do {
            try Auth.auth().signOut()
        } catch {
            ErrorReporter.shared.report(error, area: "Sign out")
        }
    }

    /// Writes anything not yet on the server right away (used when the app leaves the
    /// foreground). Doesn't re-read from the server; `refresh()` does both.
    func syncNow() {
        guard Auth.auth().currentUser != nil else { return }
        pushAll()
    }

    /// The "Sync now" button: reconnects, re-reads every collection from the server,
    /// merges, writes local changes, and reports if the server can't be reached.
    func refresh(userInitiated: Bool = true) {
        guard let user = Auth.auth().currentUser else {
            status = .signedOut
            if userInitiated {
                ErrorReporter.shared.report(message: "You're signed out on this device, so there's nothing to sync.",
                                            area: "Sync")
            }
            return
        }
        Firestore.firestore().enableNetwork()
        startChannels(for: user)
        refreshTimeout?.cancel()
        refreshTimeout = Task { [weak self] in
            try? await Task.sleep(for: .seconds(20))
            guard let self, !Task.isCancelled, self.status == .syncing || self.status == .waitingForNetwork else { return }
            let waiting = self.channels.filter { !$0.isConfirmed }.map(\.name)
            self.status = .waitingForNetwork
            ErrorReporter.shared.report(
                message: "Couldn't reach the sync server in 20 seconds. Progress is saved here and will sync once it connects.",
                area: "Sync",
                context: ["waitingOn": waiting.joined(separator: ","),
                          "pendingCommits": "\(self.pendingCommits)",
                          "lastConfirmed": self.lastConfirmed.map { "\($0)" } ?? "never",
                          "trigger": userInitiated ? "button" : "foreground"],
                show: userInitiated)
        }
    }

    private func appBecameActive() {
        guard Auth.auth().currentUser != nil, !channels.isEmpty else { return }
        // A listener can go quiet while the app sits in the background for hours.
        if let lastConfirmed, Date.now.timeIntervalSince(lastConfirmed) < 60 { return }
        refresh(userInitiated: false)
    }

    // MARK: Lifecycle

    private func userChanged(_ user: User?) {
        stopChannels()
        guard let user else {
            userEmail = nil
            status = .signedOut
            return
        }
        userEmail = user.email
        startChannels(for: user)
    }

    private func startChannels(for user: User) {
        stopChannels()
        status = .syncing
        let root = Firestore.firestore().collection("users").document(user.uid)
        channels = Self.makeChannels()
        for channel in channels {
            channel.start(root: root, context: context, engine: self)
        }
    }

    private func stopChannels() {
        channels.forEach { $0.stop() }
        channels = []
        pushTask?.cancel()
        refreshTimeout?.cancel()
        pendingCommits = 0
    }

    private func localDidSave() {
        guard !applyingRemote, !channels.isEmpty else { return }
        // Debounce bursts of saves (a review writes several records at once).
        pushTask?.cancel()
        pushTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(2))
            guard !Task.isCancelled else { return }
            self?.pushAll()
        }
    }

    fileprivate func pushAll() {
        guard channels.allSatisfy(\.isReady) else { return }
        for channel in channels { channel.push(context: context, engine: self) }
        markSyncedIfDone()
    }

    /// Up to date once every listener has heard from the server and no write is waiting.
    private func markSyncedIfDone() {
        guard !channels.isEmpty, pendingCommits == 0, channels.allSatisfy(\.isConfirmed) else { return }
        if case .failed = status { return }
        lastConfirmed = .now
        refreshTimeout?.cancel()
        status = .upToDate(.now)
    }

    // MARK: Called by channels

    fileprivate func applyRemote(_ work: () -> Void) {
        applyingRemote = true
        work()
        if context.hasChanges {
            do { try context.save() } catch {
                ErrorReporter.shared.report(error, area: "Sync", context: ["step": "saving merged records"])
            }
        }
        applyingRemote = false
    }

    fileprivate func channelConfirmed() {
        markSyncedIfDone()
    }

    fileprivate func channelBecameReady() {
        if channels.allSatisfy(\.isReady) { pushAll() }
    }

    fileprivate func commitStarted() {
        pendingCommits += 1
        status = .syncing
        // A commit only completes once the server confirms it; offline it waits.
        Task { [weak self] in
            try? await Task.sleep(for: .seconds(8))
            guard let self, self.pendingCommits > 0, self.status == .syncing else { return }
            self.status = .waitingForNetwork
        }
    }

    fileprivate func commitFinished(_ error: Error?, collection: String, count: Int) {
        pendingCommits = max(0, pendingCommits - 1)
        if let error {
            status = .failed(error.localizedDescription)
            ErrorReporter.shared.report(error, area: "Sync",
                                        context: ["step": "upload", "collection": collection, "records": "\(count)"])
        } else {
            if case .failed = status { status = .syncing }
            markSyncedIfDone()
        }
    }

    /// Firestore stops a listener for good after an error; "Sync now" starts a new one.
    fileprivate func listenerFailed(_ error: Error, collection: String) {
        refreshTimeout?.cancel()
        status = .failed(error.localizedDescription)
        ErrorReporter.shared.report(error, area: "Sync", context: ["step": "listen", "collection": collection])
    }

    fileprivate func recordFailed(_ error: Error, collection: String, documentID: String, step: String) {
        ErrorReporter.shared.report(error, area: "Sync",
                                    context: ["step": step, "collection": collection, "document": documentID])
    }

    // MARK: Model mappings

    private static func makeChannels() -> [AnySyncChannel] {
        [
            SyncChannel<TopicProgress, TopicProgressRecord>(
                record: { TopicProgressRecord(topicID: $0.topicID, status: $0.statusRaw,
                                              startedAt: Millis.from($0.startedAt),
                                              masteredAt: Millis.from($0.masteredAt),
                                              conceptDoneAt: Millis.from($0.conceptDoneAt)) },
                update: { m, r in
                    m.statusRaw = r.status
                    m.startedAt = Millis.date(r.startedAt)
                    m.masteredAt = Millis.date(r.masteredAt)
                    m.conceptDoneAt = Millis.date(r.conceptDoneAt)
                },
                create: { TopicProgress(topicID: $0.topicID) }),
            SyncChannel<ReviewCard, ReviewCardRecord>(
                record: { ReviewCardRecord(topicID: $0.topicID, stability: $0.stability, difficulty: $0.difficulty,
                                           due: Millis.from($0.due), lastReview: Millis.from($0.lastReview),
                                           reps: $0.reps, lapses: $0.lapses) },
                update: { m, r in
                    m.stability = r.stability
                    m.difficulty = r.difficulty
                    m.due = Millis.date(r.due)
                    m.lastReview = Millis.date(r.lastReview)
                    m.reps = r.reps
                    m.lapses = r.lapses
                },
                create: { ReviewCard(topicID: $0.topicID) }),
            SyncChannel<FeedCardState, FeedCardStateRecord>(
                record: { FeedCardStateRecord(cardID: $0.cardID, timesSeen: $0.timesSeen,
                                              lastSeen: Millis.from($0.lastSeen), saved: $0.saved,
                                              savedAt: Millis.from($0.savedAt),
                                              lastAnswered: Millis.from($0.lastAnswered),
                                              lastCorrect: $0.lastCorrect) },
                update: { m, r in
                    m.timesSeen = r.timesSeen
                    m.lastSeen = Millis.date(r.lastSeen)
                    m.saved = r.saved
                    m.savedAt = Millis.date(r.savedAt)
                    m.lastAnswered = Millis.date(r.lastAnswered)
                    m.lastCorrect = r.lastCorrect
                },
                create: { FeedCardState(cardID: $0.cardID) }),
            SyncChannel<AttemptLog, AttemptLogRecord>(
                record: { AttemptLogRecord(problemID: $0.problemID, topicID: $0.topicID, context: $0.context,
                                           correct: $0.correct, usedHint: $0.usedHint, response: $0.response,
                                           date: Millis.from($0.date)) },
                update: { m, r in m.date = Millis.date(r.date) },
                create: { AttemptLog(problemID: $0.problemID, topicID: $0.topicID, context: $0.context,
                                     correct: $0.correct, usedHint: $0.usedHint, response: $0.response) }),
            SyncChannel<SelfExplanation, SelfExplanationRecord>(
                record: { SelfExplanationRecord(topicID: $0.topicID, text: $0.text, feedback: $0.feedback,
                                                date: Millis.from($0.date)) },
                update: { m, r in
                    m.text = r.text
                    m.feedback = r.feedback
                    m.date = Millis.date(r.date)
                },
                create: { SelfExplanation(topicID: $0.topicID, text: $0.text, feedback: $0.feedback) }),
            SyncChannel<GeneratedFeedCard, GeneratedFeedCardRecord>(
                record: { GeneratedFeedCardRecord(cardID: $0.cardID, topicID: $0.topicID, json: $0.json,
                                                  createdAt: Millis.from($0.createdAt)) },
                update: { m, r in
                    m.topicID = r.topicID
                    m.json = r.json
                    m.createdAt = Millis.date(r.createdAt)
                },
                create: { GeneratedFeedCard(cardID: $0.cardID) }),
        ]
    }
}

// MARK: - Channels

@MainActor
private protocol AnySyncChannel: AnyObject {
    var isReady: Bool { get }
    var isConfirmed: Bool { get }
    var name: String { get }
    func start(root: DocumentReference, context: ModelContext, engine: SyncEngine)
    func push(context: ModelContext, engine: SyncEngine)
    func stop()
}

/// Keeps one SwiftData model type in step with one Firestore collection.
@MainActor
private final class SyncChannel<M: PersistentModel, R: SyncRecord>: AnySyncChannel {
    let record: (M) -> R
    let update: (M, R) -> Void
    let create: (R) -> M

    private var collection: CollectionReference?
    private var listener: ListenerRegistration?
    /// The last copy of each record seen on (or sent to) the server, by key.
    private var remote: [String: R] = [:]
    private(set) var isReady = false
    /// Has heard from the server since it started, not only from the local cache.
    private(set) var isConfirmed = false
    var name: String { R.collection }

    init(record: @escaping (M) -> R, update: @escaping (M, R) -> Void, create: @escaping (R) -> M) {
        self.record = record
        self.update = update
        self.create = create
    }

    func start(root: DocumentReference, context: ModelContext, engine: SyncEngine) {
        let ref = root.collection(R.collection)
        collection = ref
        // Metadata changes too, so we learn when the server (not just the cache) has answered.
        listener = ref.addSnapshotListener(includeMetadataChanges: true) { [weak self, weak engine] snapshot, error in
            MainActor.assumeIsolated {
                guard let self, let engine else { return }
                if let error { self.isConfirmed = false; engine.listenerFailed(error, collection: R.collection); return }
                guard let snapshot else { return }
                self.receive(snapshot, context: context, engine: engine)
                if !snapshot.metadata.isFromCache {
                    self.isConfirmed = true
                    engine.channelConfirmed()
                }
            }
        }
    }

    func stop() {
        listener?.remove()
        listener = nil
        remote = [:]
        isReady = false
        isConfirmed = false
    }

    private func locals(_ context: ModelContext) -> [String: M] {
        let all = (try? context.fetch(FetchDescriptor<M>())) ?? []
        var byKey: [String: M] = [:]
        for m in all where byKey[record(m).key] == nil { byKey[record(m).key] = m }
        return byKey
    }

    private func receive(_ snapshot: QuerySnapshot, context: ModelContext, engine: SyncEngine) {
        let incoming: [R] = snapshot.documentChanges.compactMap { change in
            guard change.type != .removed else { return nil }
            do {
                return try change.document.data(as: R.self)
            } catch {
                engine.recordFailed(error, collection: R.collection, documentID: change.document.documentID,
                                    step: "decode")
                return nil
            }
        }
        if !incoming.isEmpty {
            engine.applyRemote {
                var local = locals(context)
                for r in incoming {
                    remote[r.key] = r
                    if let m = local[r.key] {
                        let mine = record(m)
                        let merged = R.merge(mine, r)
                        if merged != mine { update(m, merged) }
                    } else {
                        let m = create(r)
                        update(m, r)
                        context.insert(m)
                        local[r.key] = m
                    }
                }
            }
        }
        let wasReady = isReady
        isReady = true
        if !wasReady { engine.channelBecameReady() }
        else if !incoming.isEmpty { push(context: context, engine: engine) }
    }

    /// Writes every local record that differs from the server's copy.
    func push(context: ModelContext, engine: SyncEngine) {
        guard isReady, let collection else { return }
        var outgoing: [R] = []
        engine.applyRemote {
            for (key, m) in locals(context) {
                var mine = record(m)
                if let theirs = remote[key] {
                    let merged = R.merge(mine, theirs)
                    if merged != mine { update(m, merged); mine = merged }
                    if merged == theirs { continue }
                }
                outgoing.append(mine)
            }
        }
        guard !outgoing.isEmpty else { return }
        let db = collection.firestore
        // Firestore allows 500 writes per batch.
        for start in stride(from: 0, to: outgoing.count, by: 450) {
            let batch = db.batch()
            for r in outgoing[start..<min(start + 450, outgoing.count)] {
                do {
                    try batch.setData(from: r, forDocument: collection.document(r.documentID))
                    remote[r.key] = r
                } catch {
                    engine.recordFailed(error, collection: R.collection, documentID: r.documentID, step: "encode")
                }
            }
            let count = min(start + 450, outgoing.count) - start
            engine.commitStarted()
            batch.commit { [weak engine] error in
                MainActor.assumeIsolated { engine?.commitFinished(error, collection: R.collection, count: count) }
            }
        }
    }
}
