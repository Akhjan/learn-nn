import SwiftUI
import SwiftData

/// Full-screen vertical swipe feed: tidbits about what you're learning, quick checks
/// mixed in, due reviews pulled in as quiz cards, and a gentle stop after each session.
struct FeedView: View {
    @Environment(\.modelContext) private var context
    @Environment(ContentStore.self) private var content
    @Query private var progress: [TopicProgress]
    @Query private var reviewCards: [ReviewCard]
    @Query private var states: [FeedCardState]
    @Query private var generated: [GeneratedFeedCard]

    @State private var filter: FeedFilter = .forYou
    @State private var items: [FeedItem] = []
    @State private var currentID: String?
    @State private var answers: [String: Int] = [:]     // item id -> chosen option
    @State private var batch = 0
    @State private var built = false
    @State private var askCard: FeedCard?
    @State private var lessonTopic: Topic?

    var body: some View {
        ZStack(alignment: .top) {
            Theme.ink.ignoresSafeArea()
            if built && items.isEmpty {
                emptyState
            } else {
                pager
            }
            header
        }
        .overlay(alignment: .bottomTrailing) { rail }
        .toolbar(.hidden)
        .onAppear { if !built { rebuild() } }
        .onChange(of: filter) { rebuild() }
        .onChange(of: currentID) { markSeen() }
        .sheet(item: $askCard) { card in
            FeedAskSheet(card: card, answered: isAnswered(card))
        }
        .navigationDestination(item: $lessonTopic) { topic in
            if let lesson = content.lessons[topic.id] {
                LessonView(topic: topic, lesson: lesson)
            }
        }
    }

    // MARK: - Pager

    private var pager: some View {
        ScrollView(.vertical) {
            LazyVStack(spacing: 0) {
                ForEach(items) { item in
                    page(item)
                        .containerRelativeFrame([.horizontal, .vertical])
                        .id(item.id)
                }
            }
            .scrollTargetLayout()
        }
        .scrollTargetBehavior(.paging)
        .scrollPosition(id: $currentID)
        .scrollIndicators(.hidden)
    }

    @ViewBuilder
    private func page(_ item: FeedItem) -> some View {
        switch item {
        case .card(let card, let isDue, _):
            FeedCardPage(card: card, isDueReview: isDue, stageTitle: stageTitle(card),
                         chosen: answers[item.id]) { choice in
                answer(item: item, card: card, choice: choice)
            }
        case .end(let b):
            FeedEndPage(stats: stats(forBatch: b), onMore: loadMore)
        }
    }

    // MARK: - Header and rail

    private var header: some View {
        VStack(spacing: 10) {
            ScrollView(.horizontal) {
                HStack(spacing: 8) {
                    chip("For you", .forYou)
                    ForEach(openStages) { stage in chip(stage.title, .stage(stage.id)) }
                    chip("Peek ahead", .peekAhead)
                    chip("Saved", .saved)
                }
                .padding(.horizontal, 16)
            }
            .scrollIndicators(.hidden)
            if let position = positionInBatch {
                let pos = position.0, count = position.1
                HStack(spacing: 10) {
                    Text("\(pos) / \(count)").font(Theme.mono(12)).foregroundStyle(Theme.muted)
                    GeometryReader { geo in
                        Capsule().fill(Theme.track)
                            .overlay(alignment: .leading) {
                                Capsule().fill(Theme.accentText)
                                    .frame(width: geo.size.width * CGFloat(pos) / CGFloat(max(count, 1)))
                            }
                    }
                    .frame(height: 3)
                    let s = stats(forBatch: currentBatch)
                    Text("\(s.right) of \(s.answered) right").font(.system(size: 12)).foregroundStyle(Theme.muted)
                }
                .padding(.horizontal, 18)
                .animation(.easeOut(duration: 0.25), value: pos)
            }
        }
        .padding(.top, 8)
        .padding(.bottom, 14)
        .background(LinearGradient(colors: [Theme.ink, Theme.ink, Theme.ink.opacity(0)], startPoint: .top, endPoint: .bottom))
    }

    private func chip(_ title: String, _ value: FeedFilter) -> some View {
        let on = filter == value
        return Button(title) { filter = value }
            .font(.system(size: 13, weight: .medium))
            .foregroundStyle(on ? .white : Theme.muted)
            .padding(.horizontal, 12)
            .frame(minHeight: 32)
            .background(Capsule().fill(on ? Theme.accent : Theme.surface))
            .overlay(Capsule().stroke(on ? Theme.accent : Theme.border, lineWidth: 1))
            .buttonStyle(.plain)
            .accessibilityAddTraits(on ? .isSelected : [])
    }

    @ViewBuilder
    private var rail: some View {
        if let card = currentCard {
            let saved = states.first { $0.cardID == card.id }?.saved == true
            let lesson = card.topicID.flatMap { content.lessons[$0] != nil ? content.topic($0) : nil }
            VStack(spacing: 18) {
                railButton(saved ? "bookmark.fill" : "bookmark", "Save", tint: saved ? Theme.amber : Theme.text) {
                    toggleSave(card)
                }
                railButton("book", "Deeper", tint: Theme.text) { lessonTopic = lesson }
                    .disabled(lesson == nil)
                    .opacity(lesson == nil ? 0.4 : 1)
                railButton("bubble.left", "Ask", tint: Theme.text) { askCard = card }
            }
            .padding(.trailing, 12)
            .padding(.bottom, 28)
        }
    }

    private func railButton(_ symbol: String, _ label: String, tint: Color, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            VStack(spacing: 4) {
                Image(systemName: symbol)
                    .font(.system(size: 19, weight: .semibold))
                    .foregroundStyle(tint)
                    .frame(width: 48, height: 48)
                    .background(Circle().fill(Theme.raised.opacity(0.85)))
                Text(label).font(.system(size: 11)).foregroundStyle(Theme.muted)
            }
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
    }

    private var emptyState: some View {
        VStack(spacing: 12) {
            Image(systemName: filter == .saved ? "bookmark" : "sparkles")
                .font(.system(size: 34)).foregroundStyle(Theme.accentText)
            Text(filter == .saved ? "Nothing saved yet" : "No cards here yet")
                .font(Theme.display(22))
            Text(filter == .saved ? "Tap Save on a card to keep it here." : "Try another filter.")
                .foregroundStyle(Theme.muted)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Data

    private var ctx: FeedBuilder.Context {
        FeedBuilder.Context(content: content, progress: progress.byTopic, reviewCards: reviewCards,
                            states: Dictionary(states.map { ($0.cardID, $0) }, uniquingKeysWith: { a, _ in a }))
    }

    /// Stages that have feed cards and at least one open topic.
    private var openStages: [Stage] {
        let c = ctx
        let withCards = Set(FeedLibrary.cards.filter { $0.kind != .peek }.map { FeedBuilder.stage(of: $0, c) })
        return content.curriculum.stages.filter { stage in
            withCards.contains(stage.id) &&
            content.topics(in: stage).contains { content.status(of: $0, progress: c.progress) != .locked }
        }
    }

    private func stageTitle(_ card: FeedCard) -> String {
        let id = FeedBuilder.stage(of: card, ctx)
        return content.curriculum.stages.first { $0.id == id }.map { "Stage \($0.number) · \($0.title)" } ?? ""
    }

    private var currentItem: FeedItem? {
        items.first { $0.id == currentID } ?? items.first
    }

    private var currentCard: FeedCard? {
        if case .card(let card, _, _) = currentItem { return card }
        return nil
    }

    private var currentBatch: Int {
        guard let item = currentItem, let i = items.firstIndex(of: item) else { return 0 }
        return items[..<i].filter { if case .end = $0 { true } else { false } }.count
    }

    /// Cards that belong to a batch (the cards before its end page).
    private func cards(inBatch b: Int) -> [FeedItem] {
        var batchIndex = 0
        var result: [FeedItem] = []
        for item in items {
            if case .end = item { batchIndex += 1; continue }
            if batchIndex == b { result.append(item) }
        }
        return result
    }

    private var positionInBatch: (Int, Int)? {
        guard let item = currentItem, case .card = item else { return nil }
        let batchItems = cards(inBatch: currentBatch)
        guard let i = batchItems.firstIndex(of: item) else { return nil }
        return (i + 1, batchItems.count)
    }

    struct BatchStats { var cards = 0, answered = 0, right = 0, reviews = 0, saved = 0 }

    private func stats(forBatch b: Int) -> BatchStats {
        var s = BatchStats()
        for item in cards(inBatch: b) {
            guard case .card(let card, let isDue, _) = item else { continue }
            s.cards += 1
            if let chosen = answers[item.id] {
                s.answered += 1
                if chosen == card.answer { s.right += 1 }
                if isDue { s.reviews += 1 }
            }
            if states.first(where: { $0.cardID == card.id })?.saved == true { s.saved += 1 }
        }
        return s
    }

    private func isAnswered(_ card: FeedCard) -> Bool {
        items.contains { item in
            if case .card(let c, _, _) = item, c.id == card.id { return answers[item.id] != nil }
            return false
        }
    }

    // MARK: - Actions

    private func rebuild() {
        batch = 0
        answers = [:]
        items = makeBatch(exclude: [])
        currentID = items.first?.id
        built = true
        topUpWithAI()
    }

    private func loadMore() {
        let used = Set(items.compactMap { if case .card(let c, _, _) = $0 { c.id } else { nil } })
        var next = makeBatch(exclude: used)
        if next.count <= 1 { next = makeBatch(exclude: []) }   // ran out: start over, least-recent first
        items.append(contentsOf: next)
        currentID = next.first?.id
        topUpWithAI()
    }

    private func makeBatch(exclude: Set<String>) -> [FeedItem] {
        let c = ctx
        let due = FeedBuilder.dueTopics(c)
        let picked = FeedBuilder.session(filter, ctx: c, library: library, exclude: exclude)
        guard !picked.isEmpty else { return [] }
        let start = items.count
        var batchItems: [FeedItem] = picked.enumerated().map { i, card in
            .card(card, isDueReview: card.kind == .quiz && card.topicID.map(due.contains) == true, slot: start + i)
        }
        if filter != .saved {
            batchItems.append(.end(batch: batch))
            batch += 1
        }
        return batchItems
    }

    /// Bundled cards plus any the tutor has written.
    private var library: [FeedCard] {
        let bundledIDs = Set(FeedLibrary.cards.map(\.id))
        return FeedLibrary.cards + generated.compactMap(\.card).filter { !bundledIDs.contains($0.id) }
    }

    /// Asks the tutor for fresh cards on your current topic when the bundled ones run low.
    private func topUpWithAI() {
        guard FeedAI.isEnabled, let topic = content.nextTopic(progress: progress.byTopic) else { return }
        FeedAI.topUpIfNeeded(topic: topic, lesson: content.lessons[topic.id], existing: library,
                             states: ctx.states, context: context)
    }

    private func state(for cardID: String) -> FeedCardState {
        if let s = states.first(where: { $0.cardID == cardID }) { return s }
        let s = FeedCardState(cardID: cardID)
        context.insert(s)
        return s
    }

    private func markSeen() {
        guard let card = currentCard else { return }
        let s = state(for: card.id)
        s.timesSeen += 1
        s.lastSeen = .now
        try? context.save()
    }

    private func toggleSave(_ card: FeedCard) {
        let s = state(for: card.id)
        s.saved.toggle()
        s.savedAt = s.saved ? .now : nil
        try? context.save()
    }

    private func answer(item: FeedItem, card: FeedCard, choice: Int) {
        guard answers[item.id] == nil else { return }
        answers[item.id] = choice
        _ = FeedGrader.record(card: card, chosen: choice, reviewCards: reviewCards,
                              state: state(for: card.id), context: context)
    }
}

// MARK: - Pages

struct FeedCardPage: View {
    let card: FeedCard
    let isDueReview: Bool
    let stageTitle: String
    let chosen: Int?
    let onAnswer: (Int) -> Void

    var body: some View {
        ZStack {
            RadialGradient(colors: [glow.opacity(0.13), .clear], center: .init(x: 0.2, y: 0), startRadius: 0, endRadius: 420)
                .ignoresSafeArea()
            VStack(alignment: .leading, spacing: 16) {
                tag
                Text(card.title)
                    .font(Theme.display(28))
                    .foregroundStyle(Theme.text)
                    .minimumScaleFactor(0.8)
                    .fixedSize(horizontal: false, vertical: true)
                if let text = card.body { FeedText(text) }
                if let visual = card.visual { FeedVisual(name: visual) }
                if let formula = card.formula {
                    Text(formula)
                        .font(Theme.mono(21, .medium))
                        .foregroundStyle(Theme.text)
                        .minimumScaleFactor(0.6)
                        .lineLimit(1)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6)
                }
                if let code = card.code { FeedCode(code) }
                if card.kind == .quiz { quiz }
            }
            .padding(.leading, 24)
            .padding(.trailing, 76)
            .padding(.top, 96)
            .padding(.bottom, 24)
            .frame(maxWidth: 640, alignment: .leading)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var glow: Color {
        switch card.kind {
        case .quiz: isDueReview ? Theme.amber : Theme.mint
        case .peek: Color(hex: 0x8B5CF6)
        default: Theme.accent
        }
    }

    private var tag: some View {
        let (label, color): (String, Color) = switch card.kind {
        case .quiz: (isDueReview ? "Due review" : "Quick check", isDueReview ? Theme.amber : Theme.mint)
        case .peek: ("Peek ahead", Color(hex: 0xB79CFF))
        case .myth: ("Myth vs fact", Theme.accentText)
        case .history: ("History", Theme.accentText)
        case .code: ("Code", Theme.accentText)
        case .tidbit: ("Did you know", Theme.accentText)
        }
        return Text(stageTitle.isEmpty ? label : "\(label) · \(stageTitle)")
            .font(.system(size: 12, weight: .semibold))
            .foregroundStyle(color)
            .lineLimit(1)
            .padding(.horizontal, 10).padding(.vertical, 4)
            .background(Capsule().fill(Theme.raised))
    }

    @ViewBuilder
    private var quiz: some View {
        let options = card.options ?? []
        let mono = options.allSatisfy(isCodeLike)
        VStack(spacing: 10) {
            ForEach(options.indices, id: \.self) { i in
                Button { onAnswer(i) } label: {
                    Text(options[i])
                        .font(mono ? Theme.mono(15) : .system(size: 16, weight: .medium))
                        .foregroundStyle(Theme.text)
                        .multilineTextAlignment(.leading)
                        .frame(maxWidth: .infinity, minHeight: 26, alignment: .leading)
                        .padding(.horizontal, 14).padding(.vertical, 12)
                        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(fill(i)))
                        .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(stroke(i), lineWidth: 1))
                }
                .buttonStyle(.plain)
                .disabled(chosen != nil)
            }
        }
        if let chosen {
            let right = chosen == card.answer
            Callout(kind: right ? .success : .failure) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(right ? "Right" : "Not quite")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(right ? Theme.mint : Theme.accentText)
                    if let e = card.explanation { FeedText(e, size: 15) }
                }
            }
            Text(right ? (isDueReview ? "Review done. Rescheduled." : "Logged.")
                       : "Missed. This topic comes back in your reviews soon.")
                .font(.system(size: 13))
                .foregroundStyle(right ? Theme.mint : Theme.muted)
        }
    }

    private func isCodeLike(_ s: String) -> Bool {
        s == "error" || s.contains("(") || s.contains("[") || Double(s) != nil || s.contains("np.")
    }

    private func fill(_ i: Int) -> Color {
        guard let chosen else { return Theme.surface }
        if i == card.answer { return Theme.mintTint }
        if i == chosen { return Theme.accentTint }
        return Theme.surface
    }

    private func stroke(_ i: Int) -> Color {
        guard let chosen else { return Theme.border }
        if i == card.answer { return Theme.mint }
        if i == chosen { return Theme.accent }
        return Theme.border
    }
}

struct FeedEndPage: View {
    let stats: FeedView.BatchStats
    let onMore: () -> Void

    var body: some View {
        VStack(spacing: 18) {
            Text("Session done")
                .font(.system(size: 12, weight: .semibold)).foregroundStyle(Theme.mint)
                .padding(.horizontal, 10).padding(.vertical, 4)
                .background(Capsule().fill(Theme.raised))
            if stats.answered > 0 {
                Text("\(stats.right) / \(stats.answered)")
                    .font(Theme.display(56)).foregroundStyle(Theme.mint)
            }
            Text("Nice. That's a good stopping point.")
                .font(Theme.display(26)).multilineTextAlignment(.center)
            HStack(spacing: 10) {
                stat("\(stats.cards)", "cards")
                stat("\(stats.reviews)", stats.reviews == 1 ? "review cleared" : "reviews cleared")
                stat("\(stats.saved)", "saved")
            }
            Text("Misses come back in your review queue, and the feed leans on them next time.")
                .font(.system(size: 15)).foregroundStyle(Theme.body).multilineTextAlignment(.center)
            Button("Keep going", action: onMore)
                .buttonStyle(.secondary)
                .frame(maxWidth: 280)
        }
        .padding(.horizontal, 32)
        .padding(.top, 60)
        .frame(maxWidth: 520)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(RadialGradient(colors: [Theme.mint.opacity(0.12), .clear], center: .init(x: 0.5, y: 0.1),
                                   startRadius: 0, endRadius: 420).ignoresSafeArea())
    }

    private func stat(_ value: String, _ label: String) -> some View {
        VStack(spacing: 2) {
            Text(value).font(Theme.display(22)).foregroundStyle(Theme.text)
            Text(label).font(.system(size: 12)).foregroundStyle(Theme.muted)
        }
        .padding(.horizontal, 12).padding(.vertical, 10)
        .background(RoundedRectangle(cornerRadius: 14).fill(Theme.surface))
        .overlay(RoundedRectangle(cornerRadius: 14).stroke(Theme.border, lineWidth: 1))
    }
}

// MARK: - Small pieces

/// Inline Markdown (bold, italics, `code`).
struct FeedText: View {
    let text: String
    var size: CGFloat = 17
    init(_ text: String, size: CGFloat = 17) { self.text = text; self.size = size }

    var body: some View {
        let attributed = (try? AttributedString(markdown: text, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)))
            ?? AttributedString(text)
        Text(attributed)
            .font(.system(size: size))
            .foregroundStyle(Theme.body)
            .lineSpacing(3)
            .fixedSize(horizontal: false, vertical: true)
    }
}

struct FeedCode: View {
    let code: String
    init(_ code: String) { self.code = code }

    var body: some View {
        ScrollView(.horizontal) {
            Text(code)
                .fixedSize()
                .font(Theme.mono(14))
                .foregroundStyle(Theme.text)
                .lineSpacing(4)
                .padding(14)
        }
        .scrollIndicators(.hidden)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Theme.codeBg))
        .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(Theme.border, lineWidth: 1))
    }
}

/// Built-in drawings a card can name with "visual".
struct FeedVisual: View {
    let name: String

    var body: some View {
        Group {
            switch name {
            case "broadcast": broadcast
            case "basis": basis
            default: EmptyView()
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity)
        .background(RoundedRectangle(cornerRadius: 18, style: .continuous).fill(Theme.surface))
        .overlay(RoundedRectangle(cornerRadius: 18, style: .continuous).stroke(Theme.border, lineWidth: 1))
    }

    /// (3,1) + (1,4) = (3,4)
    private var broadcast: some View {
        HStack(alignment: .center, spacing: 10) {
            grid(rows: 3, cols: 1, color: Theme.accent, label: "(3,1)")
            Text("+").font(.title3).foregroundStyle(Theme.text)
            grid(rows: 1, cols: 4, color: Theme.amber, label: "(1,4)")
            Text("=").font(.title3).foregroundStyle(Theme.text)
            grid(rows: 3, cols: 4, color: Theme.mint, label: "(3,4)")
        }
        .accessibilityElement()
        .accessibilityLabel("A 3 by 1 column plus a 1 by 4 row gives a 3 by 4 grid")
    }

    private func grid(rows: Int, cols: Int, color: Color, label: String) -> some View {
        VStack(spacing: 8) {
            VStack(spacing: 3) {
                ForEach(0..<rows, id: \.self) { _ in
                    HStack(spacing: 3) {
                        ForEach(0..<cols, id: \.self) { _ in
                            RoundedRectangle(cornerRadius: 3).fill(color.opacity(0.85)).frame(width: 15, height: 15)
                        }
                    }
                }
            }
            .frame(height: 51)
            Text(label).font(Theme.mono(11)).foregroundStyle(Theme.muted)
        }
    }

    /// The unit grid and the same grid after [[2, ½], [0, 2]], with î and ĵ.
    private var basis: some View {
        Canvas { ctx, size in
            let u = min(size.width / 10, 28)
            func panel(_ ox: CGFloat, _ m: (CGFloat, CGFloat, CGFloat, CGFloat)) {
                let o = CGPoint(x: ox, y: size.height - 16)
                func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
                    CGPoint(x: o.x + (m.0 * x + m.1 * y) * u, y: o.y - (m.2 * x + m.3 * y) * u)
                }
                var lines = Path()
                for k in 0...3 {
                    let k = CGFloat(k)
                    lines.move(to: p(k, 0)); lines.addLine(to: p(k, 3))
                    lines.move(to: p(0, k)); lines.addLine(to: p(3, k))
                }
                ctx.stroke(lines, with: .color(Theme.track), lineWidth: 1)
                var i = Path(); i.move(to: p(0, 0)); i.addLine(to: p(1, 0))
                var j = Path(); j.move(to: p(0, 0)); j.addLine(to: p(0, 1))
                ctx.stroke(i, with: .color(Theme.accent), style: .init(lineWidth: 3, lineCap: .round))
                ctx.stroke(j, with: .color(Theme.amber), style: .init(lineWidth: 3, lineCap: .round))
            }
            panel(8, (1, 0, 0, 1))
            panel(size.width / 2 - 10, (1, 0.25, 0, 1))
        }
        .frame(height: 110)
        .overlay(alignment: .bottomTrailing) {
            Text("[[1, ¼], [0, 1]]").font(Theme.mono(11)).foregroundStyle(Theme.muted)
        }
        .accessibilityLabel("A square grid, and the same grid sheared so the vertical lines lean right")
    }
}

// MARK: - Ask the tutor

struct FeedAskSheet: View {
    let card: FeedCard
    let answered: Bool
    @Environment(\.dismiss) private var dismiss
    @State private var question = ""
    @State private var reply: String?
    @State private var error: String?
    @State private var loading = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    Text(card.title).font(Theme.display(20)).foregroundStyle(Theme.text)
                    TextField("What's confusing? e.g. \"why does axis=0 sum columns?\"", text: $question, axis: .vertical)
                        .textFieldStyle(InsetFieldStyle())
                        .lineLimit(1...4)
                    HStack {
                        Button("Explain more") { send("Explain this card in more depth, with a small example.") }
                            .buttonStyle(.pill)
                        Button("Why does it matter?") { send("Where does this show up in machine learning?") }
                            .buttonStyle(.pill)
                    }
                    Button(loading ? "Thinking…" : "Ask") { send(question) }
                        .buttonStyle(.primary)
                        .disabled(loading || question.trimmingCharacters(in: .whitespaces).isEmpty)
                    if let reply {
                        Callout(kind: .tutor) { MarkdownMathView(markdown: reply) }
                    }
                    if let error {
                        Callout(kind: .warning) { Text(error).foregroundStyle(Theme.body) }
                    }
                }
                .padding(20)
            }
            .screenBackground()
            .navigationTitle("Ask the tutor")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
            }
        }
        .presentationDetents([.medium, .large])
    }

    private func send(_ q: String) {
        let q = q.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return }
        loading = true
        error = nil
        Task {
            do {
                reply = try await ClaudeTutor().ask(aboutCard: cardText, question: q,
                                                    hideAnswer: card.kind == .quiz && !answered)
            } catch {
                self.error = error.localizedDescription
                ErrorReporter.shared.report(error, area: "Tutor", context: ["step": "ask about card", "card": card.id],
                                            show: false)
            }
            loading = false
        }
    }

    private var cardText: String {
        var t = "Title: \(card.title)\n"
        if let b = card.body { t += "\(b)\n" }
        if let f = card.formula { t += "Formula: \(f)\n" }
        if let c = card.code { t += "Code:\n```python\n\(c)\n```\n" }
        if let o = card.options { t += "Options: " + o.joined(separator: " | ") + "\n" }
        if let e = card.explanation, card.kind != .quiz || answered { t += "Explanation: \(e)\n" }
        return t
    }
}
