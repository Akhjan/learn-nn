import Foundation
import SwiftUI

/// A small copy of the Map's spider web that the app writes to the shared App Group
/// container and the widget reads. It holds only what the widget draws, so the widget
/// needs neither SwiftData nor the bundled curriculum.
struct ProgressSnapshot: Codable, Equatable {
    enum State: String, Codable { case done, now, ready, locked }

    struct Node: Codable, Equatable {
        var ring: Int
        var angle: Double
        var lift: Double
        var state: State
    }

    /// Indices into `nodes`; -1 is the START hub.
    struct Edge: Codable, Equatable {
        var from: Int
        var to: Int
    }

    var nodes: [Node]
    var edges: [Edge]
    var mastered: Int
    /// Current stage, 1…stageCount, or stageCount + 1 once every stage is finished.
    var stage: Int
    var stageCount: Int
    var stageTitle: String
    /// The topic to work on next, if any.
    var focusTitle: String?

    var total: Int { nodes.count }
    var finished: Bool { stage > stageCount }
}

/// Reads and writes the snapshot in the App Group container. The group id comes from
/// the `LearnNNAppGroup` Info.plist key, set per platform by the LEARNNN_APP_GROUP build
/// setting (iOS uses group.ax74n.LearnNN, the Mac uses the team-prefixed form).
enum SnapshotStore {
    static let widgetKind = "ProgressWeb"

    static var groupID: String? {
        Bundle.main.object(forInfoDictionaryKey: "LearnNNAppGroup") as? String
    }

    private static var fileURL: URL? {
        guard let id = groupID, !id.isEmpty,
              let dir = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: id) else { return nil }
        return dir.appending(path: "progress-snapshot.json")
    }

    static func load() -> ProgressSnapshot? {
        guard let url = fileURL, let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(ProgressSnapshot.self, from: data)
    }

    /// Saves the snapshot and returns true when it differs from the one already stored.
    @discardableResult
    static func save(_ snapshot: ProgressSnapshot) -> Bool {
        guard let url = fileURL else { return false }
        if load() == snapshot { return false }
        do {
            try JSONEncoder().encode(snapshot).write(to: url, options: .atomic)
            return true
        } catch {
            print("Couldn't write progress snapshot: \(error)")
            return false
        }
    }
}

/// Colours of the Map, repeated here so the widget doesn't need the app's Theme.
enum WebColors {
    static let ink = Color(red: 0x0B / 255, green: 0x0D / 255, blue: 0x12 / 255)
    static let surface = Color(red: 0x14 / 255, green: 0x18 / 255, blue: 0x21 / 255)
    static let raised = Color(red: 0x1C / 255, green: 0x21 / 255, blue: 0x30 / 255)
    static let border = Color(red: 0x23 / 255, green: 0x28 / 255, blue: 0x38 / 255)
    static let track = Color(red: 0x2A / 255, green: 0x30 / 255, blue: 0x42 / 255)
    static let text = Color(red: 0xE8 / 255, green: 0xEA / 255, blue: 0xF0 / 255)
    static let muted = Color(red: 0x8A / 255, green: 0x90 / 255, blue: 0xA2 / 255)
    static let accent = Color(red: 0xE1 / 255, green: 0x1D / 255, blue: 0x48 / 255)
    static let accentText = Color(red: 0xFB / 255, green: 0x71 / 255, blue: 0x85 / 255)
    static let mint = Color(red: 0x4F / 255, green: 0xD1 / 255, blue: 0xA5 / 255)
    static let amber = Color(red: 0xF5 / 255, green: 0xB0 / 255, blue: 0x4A / 255)
}

/// The spider web without labels, sized to whatever space it gets.
/// `monochrome` draws it for the Lock Screen, where the system tints everything.
struct MiniWebView: View {
    let snapshot: ProgressSnapshot
    var monochrome = false

    private static let ringFractions: [CGFloat] = [0.30, 0.66, 0.86, 1.0]

    var body: some View {
        Canvas { ctx, size in
            let side = min(size.width, size.height)
            let center = CGPoint(x: size.width / 2, y: size.height / 2)
            let dot = max(side / 26, 2.5)
            let radius = side / 2 - dot * 1.2
            let points = positions(center: center, radius: radius)

            // Web strands
            let strand = monochrome ? Color.primary.opacity(0.25) : WebColors.raised
            let line = max(side / 220, 0.6)
            for f in Self.ringFractions {
                ctx.stroke(octagon(center: center, r: radius * f), with: .color(strand), lineWidth: line)
            }
            for k in 0..<8 {
                let a = (-90 + Double(k) * 45) * .pi / 180
                var p = Path()
                p.move(to: center)
                p.addLine(to: CGPoint(x: center.x + radius * cos(a), y: center.y + radius * sin(a)))
                ctx.stroke(p, with: .color(strand), lineWidth: line)
            }

            // Prerequisite edges
            for e in snapshot.edges {
                guard let a = point(e.from, points, center), let b = point(e.to, points, center) else { continue }
                var p = Path()
                p.move(to: a)
                p.addLine(to: b)
                let from = state(e.from), to = state(e.to)
                let lit = { (s: ProgressSnapshot.State) in s == .done || s == .now }
                let (color, width): (Color, CGFloat) =
                    if lit(from) && to == .now { (edgeColor(WebColors.accent, 1), line * 2.4) }
                    else if lit(from) && lit(to) { (edgeColor(WebColors.mint, 0.85), line * 2.2) }
                    else if lit(from) && to == .ready { (edgeColor(WebColors.amber, 0.45), line * 1.6) }
                    else { (monochrome ? Color.primary.opacity(0.18) : WebColors.border, line * 1.4) }
                ctx.stroke(p, with: .color(color), lineWidth: width)
            }

            // START hub
            let hub = CGRect(x: center.x - dot * 0.9, y: center.y - dot * 0.9, width: dot * 1.8, height: dot * 1.8)
            ctx.fill(Path(ellipseIn: hub), with: .color(monochrome ? .primary.opacity(0.6) : WebColors.surface))
            ctx.stroke(Path(ellipseIn: hub), with: .color(monochrome ? .primary : WebColors.track), lineWidth: line)

            // Nodes
            for (i, n) in snapshot.nodes.enumerated() {
                guard let p = points[i] else { continue }
                let r: CGFloat = switch n.state { case .now: dot * 0.75; case .locked: dot * 0.45; default: dot * 0.6 }
                let rect = CGRect(x: p.x - r, y: p.y - r, width: r * 2, height: r * 2)
                if n.state == .now {
                    let halo = rect.insetBy(dx: -r * 0.9, dy: -r * 0.9)
                    ctx.fill(Path(ellipseIn: halo), with: .color(monochrome ? .primary.opacity(0.3) : WebColors.accent.opacity(0.28)))
                }
                switch n.state {
                case .done:
                    ctx.fill(Path(ellipseIn: rect), with: .color(monochrome ? .primary : WebColors.mint))
                case .now:
                    ctx.fill(Path(ellipseIn: rect), with: .color(monochrome ? .primary : WebColors.accent))
                case .ready:
                    ctx.fill(Path(ellipseIn: rect), with: .color(monochrome ? .clear : WebColors.ink))
                    ctx.stroke(Path(ellipseIn: rect.insetBy(dx: line, dy: line)),
                               with: .color(monochrome ? .primary.opacity(0.8) : WebColors.amber), lineWidth: line * 1.8)
                case .locked:
                    ctx.fill(Path(ellipseIn: rect), with: .color(monochrome ? .primary.opacity(0.3) : WebColors.track))
                }
            }
        }
        .accessibilityLabel("\(snapshot.mastered) of \(snapshot.total) nodes mastered")
    }

    private func edgeColor(_ c: Color, _ opacity: Double) -> Color {
        monochrome ? .primary.opacity(opacity) : c.opacity(opacity)
    }

    private func state(_ i: Int) -> ProgressSnapshot.State {
        i < 0 ? .done : (snapshot.nodes.indices.contains(i) ? snapshot.nodes[i].state : .locked)
    }

    private func point(_ i: Int, _ points: [Int: CGPoint], _ center: CGPoint) -> CGPoint? {
        i < 0 ? center : points[i]
    }

    private func positions(center: CGPoint, radius: CGFloat) -> [Int: CGPoint] {
        var out: [Int: CGPoint] = [:]
        for (i, n) in snapshot.nodes.enumerated() {
            let r = radius * min(Self.ringFractions[min(max(n.ring, 0), Self.ringFractions.count - 1)] + n.lift, 1)
            let a = n.angle * .pi / 180
            out[i] = CGPoint(x: center.x + r * cos(a), y: center.y + r * sin(a))
        }
        return out
    }

    private func octagon(center: CGPoint, r: CGFloat) -> Path {
        var path = Path()
        for k in 0...8 {
            let a = (-90 + Double(k) * 45) * .pi / 180
            let p = CGPoint(x: center.x + r * cos(a), y: center.y + r * sin(a))
            k == 0 ? path.move(to: p) : path.addLine(to: p)
        }
        return path
    }
}

extension ProgressSnapshot {
    /// A made-up web for widget previews and the gallery: stage 2, a few nodes done.
    static let preview: ProgressSnapshot = {
        var nodes: [Node] = []
        for k in 0..<8 { nodes.append(Node(ring: 0, angle: -90 + Double(k) * 45, lift: 0, state: .done)) }
        for k in 0..<12 {
            let s: State = k < 3 ? .done : (k == 3 ? .now : (k < 6 ? .ready : .locked))
            nodes.append(Node(ring: 1, angle: -90 + 15 + Double(k) * 30, lift: 0, state: s))
        }
        for k in 0..<3 { nodes.append(Node(ring: 2, angle: -90 + Double(k) * 120, lift: 0, state: .locked)) }
        for k in 0..<3 { nodes.append(Node(ring: 3, angle: -90 + 60 + Double(k) * 120, lift: 0, state: .locked)) }
        var edges = (0..<8).map { Edge(from: -1, to: $0) }
        edges += (0..<12).map { Edge(from: $0 % 8, to: 8 + $0) }
        edges += (0..<3).map { Edge(from: 8 + $0 * 4, to: 20 + $0) }
        edges += (0..<3).map { Edge(from: 20 + $0, to: 23 + $0) }
        return ProgressSnapshot(nodes: nodes, edges: edges, mastered: 11, stage: 2, stageCount: 11,
                                stageTitle: "Linear algebra", focusTitle: "Matrix multiplication")
    }()
}
