import SwiftUI
import SwiftData

/// The prerequisite graph drawn as a spider web: rings go outward from Code to Math
/// to ML to LLMs, lines are prerequisites. Tap a node for its detail card.
struct ProgressMapView: View {
    @Environment(ContentStore.self) private var content
    @Query private var progress: [TopicProgress]
    @State private var selectedID: String?

    var body: some View {
        let graph = MapGraph(content: content, progress: progress.byTopic)
        let selected = graph.nodes.first { $0.id == selectedID } ?? graph.defaultSelection

        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                header(graph)
                legend
                // The web keeps a fixed size so its labels fit; on narrow phones it scrolls sideways.
                ScrollView(.horizontal, showsIndicators: false) {
                    WebGraphView(graph: graph, selectedID: selected?.id) { selectedID = $0 }
                        .frame(width: WebGraphView.side, height: WebGraphView.side)
                        .containerRelativeFrame(.horizontal) { width, _ in max(width, WebGraphView.side) }
                }
                .scrollBounceBehavior(.basedOnSize, axes: .horizontal)
                .defaultScrollAnchor(.center)
                .frame(height: WebGraphView.side)
                if let selected {
                    NodeDetailCard(node: selected, content: content)
                        .padding(.horizontal, 20)
                        .animation(.snappy, value: selected.id)
                }
            }
            .padding(.bottom, 24)
            .frame(maxWidth: 560)
            .frame(maxWidth: .infinity)
        }
        .screenBackground()
        #if os(iOS)
        .toolbar(.hidden, for: .navigationBar)
        #endif
    }

    private func header(_ graph: MapGraph) -> some View {
        HStack(alignment: .bottom) {
            VStack(alignment: .leading, spacing: 4) {
                Text("NN → Transformers")
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(Theme.muted)
                Text("Map")
                    .font(Theme.display(34))
                    .tracking(-0.6)
                    .foregroundStyle(Theme.text)
            }
            Spacer()
            VStack(alignment: .trailing, spacing: 2) {
                Text("\(Text("\(graph.masteredCount)").foregroundStyle(Theme.text))\(Text(" / \(graph.nodes.count)").font(Theme.display(15, .semibold)).foregroundStyle(Theme.faint))")
                    .font(Theme.display(22))
                Text("nodes mastered")
                    .font(.system(size: 12))
                    .foregroundStyle(Theme.muted)
            }
        }
        .padding(.horizontal, 20)
        .padding(.top, 16)
    }

    private var legend: some View {
        HStack(spacing: 14) {
            LegendDot(label: "Mastered") { Circle().fill(Theme.mint) }
            LegendDot(label: "Now") { Circle().fill(Theme.accent) }
            LegendDot(label: "Ready") { Circle().strokeBorder(Theme.amber, lineWidth: 2) }
            LegendDot(label: "Locked") { Circle().fill(Theme.track) }
        }
        .padding(.horizontal, 20)
    }
}

private struct LegendDot<Shape: View>: View {
    let label: String
    @ViewBuilder var shape: Shape
    var body: some View {
        HStack(spacing: 5) {
            shape.frame(width: 8, height: 8)
            Text(label).font(.system(size: 11)).foregroundStyle(Theme.muted)
        }
    }
}

// MARK: - Graph model

enum NodeState {
    case done, now, ready, locked

    var label: String {
        switch self {
        case .done: "Mastered"
        case .now: "In progress"
        case .ready: "Ready"
        case .locked: "Locked"
        }
    }
    var color: Color {
        switch self {
        case .done: Theme.mint
        case .now: Theme.accentText
        case .ready: Theme.amber
        case .locked: Theme.muted
        }
    }
    var lit: Bool { self == .done || self == .now }
}

struct MapNode: Identifiable {
    let id: String
    let title: String
    let short: String
    let stage: Stage
    let topic: Topic?
    let state: NodeState
    let note: String
    let ring: Int
    var angle: Double = 0
    /// Extra radius (as a fraction of the web) so neighbours on a crowded ring zig-zag instead of overlapping.
    var lift: CGFloat = 0
}

struct MapEdge: Identifiable {
    let from: String
    let to: String
    var id: String { from + ">" + to }
}

struct MapGraph {
    static let startID = "_start"
    private(set) var nodes: [MapNode] = []
    private(set) var edges: [MapEdge] = []

    init(content: ContentStore, progress: [String: TopicProgress]) {
        let stages = content.curriculum.stages.sorted { $0.number < $1.number }
        var built: [MapNode] = []
        var terminalsOfPrevious: [String] = [MapGraph.startID]

        for stage in stages {
            let ring = MapGraph.ring(for: stage)
            let topics = content.topics(in: stage)
            if topics.isEmpty {
                built.append(MapNode(id: "stage-" + stage.id, title: stage.title, short: MapGraph.shorten(stage.title),
                                     stage: stage, topic: nil, state: .locked,
                                     note: "\(stage.summary) Lessons coming soon.", ring: ring))
                edges += terminalsOfPrevious.map { MapEdge(from: $0, to: "stage-" + stage.id) }
                terminalsOfPrevious = ["stage-" + stage.id]
            } else {
                for topic in topics {
                    let status = content.status(of: topic, progress: progress)
                    let hasLesson = content.lessons[topic.id] != nil
                    let state: NodeState = switch status {
                    case .mastered: .done
                    case .inProgress: .now
                    case .available: .ready
                    case .locked: .locked
                    }
                    let needs = topic.prerequisites.compactMap { content.topic($0)?.title }
                    let note: String = switch state {
                    case .done: "Mastered. It's in your review queue."
                    case .now: "In progress. Pick up where you left off."
                    case .ready: hasLesson ? topic.summary : "\(topic.summary) Lesson not written yet."
                    case .locked: needs.isEmpty ? topic.summary : "Needs: \(needs.joined(separator: ", "))."
                    }
                    built.append(MapNode(id: topic.id, title: topic.title, short: MapGraph.shorten(topic.title),
                                         stage: stage, topic: topic, state: state, note: note, ring: ring))
                    if topic.prerequisites.isEmpty {
                        edges += terminalsOfPrevious.map { MapEdge(from: $0, to: topic.id) }
                    } else {
                        edges += topic.prerequisites.map { MapEdge(from: $0, to: topic.id) }
                    }
                }
                // Topics nothing else in this stage depends on lead into the next stage.
                let required = Set(topics.flatMap(\.prerequisites))
                terminalsOfPrevious = topics.map(\.id).filter { !required.contains($0) }
            }
        }

        // Spread each ring's nodes evenly, starting at the top, offset per ring so spokes alternate.
        let rings = Dictionary(grouping: built.indices, by: { built[$0].ring })
        for (ring, indices) in rings {
            let step = 360.0 / Double(indices.count)
            let offset = ring.isMultiple(of: 2) ? 0 : step / 2
            for (k, i) in indices.enumerated() {
                built[i].angle = -90 + offset + Double(k) * step
                if indices.count > 6 && ring < 3 && !k.isMultiple(of: 2) { built[i].lift = 0.08 }
            }
        }
        let known = Set(built.map(\.id) + [MapGraph.startID])
        edges = edges.filter { known.contains($0.from) && known.contains($0.to) }
        nodes = built
    }

    var masteredCount: Int { nodes.filter { $0.state == .done }.count }

    var defaultSelection: MapNode? {
        nodes.first { $0.state == .now } ?? nodes.first { $0.state == .ready && $0.topic != nil } ?? nodes.first
    }

    func state(of id: String) -> NodeState {
        id == MapGraph.startID ? .done : (nodes.first { $0.id == id }?.state ?? .locked)
    }

    /// Code is the inner ring, then math, early ML, then sequences / LLMs / research.
    static func ring(for stage: Stage) -> Int {
        switch stage.track {
        case "code": 0
        case "math": 1
        case "ml" where stage.number <= 8: 2
        default: 3
        }
    }

    /// A label short enough to fit between crowded nodes: whole words up to ~10 characters.
    static func shorten(_ title: String) -> String {
        var out = ""
        for word in title.split(separator: " ") {
            let next = out.isEmpty ? String(word) : out + " " + word
            if !out.isEmpty && next.count > 10 { break }
            out = next
        }
        while let last = out.split(separator: " ").last, ["&", "and", "with", "from"].contains(String(last)) {
            out = out.split(separator: " ").dropLast().joined(separator: " ")
        }
        return out.hasSuffix(",") ? String(out.dropLast()) : out
    }
}

// MARK: - Web drawing

private struct WebGraphView: View {
    let graph: MapGraph
    let selectedID: String?
    let onSelect: (String) -> Void

    /// Side of the square web in points. Checked against the current curriculum
    /// (8 code + 12 math nodes) so no label overlaps a node or another label.
    static let side: CGFloat = 460
    private static let ringFractions: [CGFloat] = [0.30, 0.66, 0.86, 1.0]

    var body: some View {
        GeometryReader { geo in
            let side = min(geo.size.width, geo.size.height)
            let center = CGPoint(x: geo.size.width / 2, y: geo.size.height / 2)
            let radius = side / 2 - 34
            let points = positions(center: center, radius: radius)
            let placements = labelPlacements(points: points, center: center, bounds: CGRect(origin: .zero, size: geo.size))

            ZStack {
                TimelineView(.animation) { timeline in
                    let phase = timeline.date.timeIntervalSinceReferenceDate * 24
                    Canvas { ctx, _ in
                        drawWeb(ctx, center: center, radius: radius)
                        drawEdges(ctx, points: points, phase: phase)
                    }
                }
                .accessibilityHidden(true)

                Text("START")
                    .font(.system(size: 9, weight: .semibold))
                    .tracking(0.5)
                    .foregroundStyle(Theme.muted)
                    .frame(width: 40, height: 40)
                    .background(Theme.surface, in: Circle())
                    .overlay(Circle().stroke(Theme.track, lineWidth: 1))
                    .position(center)
                    .accessibilityHidden(true)

                ForEach(graph.nodes) { node in
                    if let p = points[node.id] {
                        NodeView(node: node, selected: node.id == selectedID,
                                 placement: placements[node.id] ?? .below) {
                            onSelect(node.id)
                        }
                        .position(p)
                    }
                }
            }
        }
    }

    private func positions(center: CGPoint, radius: CGFloat) -> [String: CGPoint] {
        var out: [String: CGPoint] = [MapGraph.startID: center]
        for node in graph.nodes {
            let r = radius * (Self.ringFractions[min(node.ring, Self.ringFractions.count - 1)] + node.lift)
            let a = node.angle * .pi / 180
            out[node.id] = CGPoint(x: center.x + r * cos(a), y: center.y + r * sin(a))
        }
        return out
    }

    /// Picks each label's side greedily, ring by ring from the centre: the side facing away
    /// from the centre first, then the others, taking the first that stays on screen and clears
    /// every node, the START hub and the labels already placed.
    private func labelPlacements(points: [String: CGPoint], center: CGPoint, bounds: CGRect) -> [String: LabelPlacement] {
        var out: [String: LabelPlacement] = [:]
        var taken: [CGRect] = []
        let dots: [(CGPoint, CGFloat)] = graph.nodes.compactMap { n in
            points[n.id].map { ($0, NodeView.dotSize(n.state) / 2 + 3) }
        } + [(center, 21)]
        let area = bounds.insetBy(dx: 2, dy: 0)
        for node in graph.nodes {
            guard let p = points[node.id] else { continue }
            let candidates = LabelPlacement.candidates(angle: node.angle)
            let fits = candidates.first { placement in
                let r = NodeView.labelRect(node: node, at: p, placement: placement)
                return area.contains(r)
                    && !taken.contains { $0.insetBy(dx: -1, dy: -1).intersects(r) }
                    && !dots.contains { d in d.0 != p && r.distance(to: d.0) < d.1 }
            }
            let chosen = fits ?? candidates[0]
            out[node.id] = chosen
            taken.append(NodeView.labelRect(node: node, at: p, placement: chosen))
        }
        return out
    }

    private func drawWeb(_ ctx: GraphicsContext, center: CGPoint, radius: CGFloat) {
        let strands = Theme.raised
        for f in Self.ringFractions {
            let r = radius * f
            var path = Path()
            for k in 0...8 {
                let a = (-90 + Double(k) * 45) * .pi / 180
                let p = CGPoint(x: center.x + r * cos(a), y: center.y + r * sin(a))
                k == 0 ? path.move(to: p) : path.addLine(to: p)
            }
            ctx.stroke(path, with: .color(strands), lineWidth: 1)
        }
        for k in 0..<8 {
            let a = (-90 + Double(k) * 45) * .pi / 180
            var path = Path()
            path.move(to: center)
            path.addLine(to: CGPoint(x: center.x + (radius + 8) * cos(a), y: center.y + (radius + 8) * sin(a)))
            ctx.stroke(path, with: .color(strands), lineWidth: 1)
        }
    }

    private func drawEdges(_ ctx: GraphicsContext, points: [String: CGPoint], phase: Double) {
        for edge in graph.edges {
            guard let a = points[edge.from], let b = points[edge.to] else { continue }
            var path = Path()
            path.move(to: a)
            path.addLine(to: b)
            let from = graph.state(of: edge.from), to = graph.state(of: edge.to)
            if from.lit && to == .now {
                ctx.stroke(path, with: .color(Theme.accentBorder), lineWidth: 2)
                ctx.stroke(path, with: .color(Theme.accent),
                           style: StrokeStyle(lineWidth: 2, lineCap: .round, dash: [6, 6], dashPhase: -phase))
            } else if from.lit && to.lit {
                ctx.stroke(path, with: .color(Theme.mint.opacity(0.85)), lineWidth: 2)
            } else if from.lit && to == .ready {
                ctx.stroke(path, with: .color(Theme.amber.opacity(0.45)), lineWidth: 1.5)
            } else {
                ctx.stroke(path, with: .color(Theme.border), lineWidth: 1.5)
            }
        }
    }
}

/// Which side of its node a label sits on.
enum LabelPlacement {
    case above, below, leading, trailing

    /// All four sides, best first: away from the centre along the main axis, then the cross
    /// axis, then the two sides facing inward.
    static func candidates(angle: Double) -> [LabelPlacement] {
        let a = angle * .pi / 180
        let dx = cos(a), dy = sin(a)
        let vertical: LabelPlacement = dy < 0 ? .above : .below
        let horizontal: LabelPlacement = dx < 0 ? .leading : .trailing
        let first = abs(dy) >= abs(dx) ? [vertical, horizontal] : [horizontal, vertical]
        return first + [first[1].opposite, first[0].opposite]
    }

    var opposite: LabelPlacement {
        switch self {
        case .above: .below
        case .below: .above
        case .leading: .trailing
        case .trailing: .leading
        }
    }
}

private extension CGRect {
    /// Distance from a point to the nearest point of the rectangle (0 inside).
    func distance(to p: CGPoint) -> CGFloat {
        let x = Swift.min(Swift.max(p.x, minX), maxX), y = Swift.min(Swift.max(p.y, minY), maxY)
        return hypot(p.x - x, p.y - y)
    }
}

private struct NodeView: View {
    let node: MapNode
    let selected: Bool
    let placement: LabelPlacement
    let action: () -> Void
    @State private var pulse = false

    var body: some View {
        Button(action: action) {
            ZStack {
                    if node.state == .now {
                        Circle()
                            .stroke(Theme.accent, lineWidth: 2)
                            .frame(width: size, height: size)
                            .scaleEffect(pulse ? 2.1 : 1)
                            .opacity(pulse ? 0 : 0.7)
                    }
                    Circle()
                        .fill(fill)
                        .overlay(Circle().strokeBorder(ring, lineWidth: 2))
                        .frame(width: size, height: size)
                if selected {
                    Circle()
                        .stroke(Theme.accentSoft, lineWidth: 2)
                        .frame(width: size + 10, height: size + 10)
                }
            }
            .frame(width: 44, height: 44)
            .contentShape(Rectangle())
            .overlay(alignment: overlayAlignment) { label }
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(node.title), \(node.state.label)")
        .onAppear {
            guard node.state == .now else { return }
            withAnimation(.easeOut(duration: 1.8).repeatForever(autoreverses: false)) { pulse = true }
        }
    }

    /// Distance from the 44pt hit frame's edge in to just outside the drawn circle (and selection ring).
    private var inset: CGFloat { 22 - size / 2 - 7 }

    private var overlayAlignment: Alignment {
        switch placement {
        case .above: .top
        case .below: .bottom
        case .leading: .leading
        case .trailing: .trailing
        }
    }

    @ViewBuilder
    private var label: some View {
        let text = Text(node.short)
            .font(Self.labelFont)
            .foregroundStyle(labelColor)
            .lineLimit(1)
            .fixedSize()
            .padding(.horizontal, 4)
            .padding(.vertical, 1)
            .background(Theme.ink.opacity(0.9), in: RoundedRectangle(cornerRadius: 4))
        switch placement {
        // A zero-size frame pinned to the hit frame's edge; the label hangs off it outward.
        case .above: text.frame(width: 0, height: 0, alignment: .bottom).offset(y: inset)
        case .below: text.frame(width: 0, height: 0, alignment: .top).offset(y: -inset)
        case .leading: text.frame(width: 0, height: 0, alignment: .trailing).offset(x: inset)
        case .trailing: text.frame(width: 0, height: 0, alignment: .leading).offset(x: -inset)
        }
    }

    private var size: CGFloat { Self.dotSize(node.state) }

    static func dotSize(_ state: NodeState) -> CGFloat {
        switch state {
        case .now: 22
        case .locked: 14
        default: 18
        }
    }

    static let labelFont = Font.system(size: 10.5, weight: .medium)
    static let labelHeight: CGFloat = 15

    /// Estimated frame of a node's label (10.5pt medium averages under 6.4pt a character,
    /// plus 8pt padding), used to keep labels apart before they are drawn.
    static func labelRect(node: MapNode, at p: CGPoint, placement: LabelPlacement) -> CGRect {
        let w = CGFloat(node.short.count) * 6.4 + 8, h = labelHeight
        let d = dotSize(node.state) / 2 + 7
        switch placement {
        case .above: return CGRect(x: p.x - w / 2, y: p.y - d - h, width: w, height: h)
        case .below: return CGRect(x: p.x - w / 2, y: p.y + d, width: w, height: h)
        case .leading: return CGRect(x: p.x - d - w, y: p.y - h / 2, width: w, height: h)
        case .trailing: return CGRect(x: p.x + d, y: p.y - h / 2, width: w, height: h)
        }
    }
    private var fill: Color {
        switch node.state {
        case .done: Theme.mint
        case .now: Theme.accent
        case .ready: Theme.ink
        case .locked: Theme.surface
        }
    }
    private var ring: Color {
        switch node.state {
        case .done: Theme.mint
        case .now: Theme.accent
        case .ready: Theme.amber
        case .locked: Theme.track
        }
    }
    private var labelColor: Color {
        switch node.state {
        case .now: .white
        case .done: Theme.body
        case .ready: Theme.text
        case .locked: Theme.faint
        }
    }
}

// MARK: - Detail card

private struct NodeDetailCard: View {
    let node: MapNode
    let content: ContentStore

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Eyebrow("Stage \(node.stage.number) · \(node.stage.track.capitalized)")
                Spacer()
                Text(node.state.label)
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(node.state.color)
            }
            Text(node.title)
                .font(Theme.display(20, .semibold))
                .foregroundStyle(Theme.text)
            Text(node.note)
                .font(.system(size: 13))
                .lineSpacing(2)
                .foregroundStyle(Theme.muted)
                .fixedSize(horizontal: false, vertical: true)

            if let topic = node.topic, let lesson = content.lessons[topic.id], node.state != .locked {
                NavigationLink {
                    LessonView(topic: topic, lesson: lesson)
                } label: {
                    Text(cta)
                }
                .buttonStyle(PrimaryButtonStyle(height: 44))
                .padding(.top, 4)
            }

            anchor
                .padding(.top, 4)
        }
        .card(radius: 20)
    }

    private var cta: String {
        switch node.state {
        case .done: "Review lesson"
        case .now: "Resume lesson"
        default: "Start lesson"
        }
    }

    @ViewBuilder
    private var anchor: some View {
        let label = Label("Anchor: \(node.stage.anchorResource)", systemImage: "book")
            .font(.system(size: 13))
            .lineLimit(1)
        if let s = node.stage.anchorURL, let url = URL(string: s) {
            Link(destination: url) { label.foregroundStyle(Theme.accentText) }
        } else {
            label.foregroundStyle(Theme.muted)
        }
    }
}
