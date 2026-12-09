import SwiftUI

/// Design tokens for the dark redesign (see the "LearnNN dark UI redesign" canvas).
/// Ink ground, layered surfaces, one crimson accent; mint = mastered, amber = ready.
enum Theme {
    // Grounds and surfaces
    static let ink = Color(hex: 0x0B0D12)
    static let surface = Color(hex: 0x141821)
    static let raised = Color(hex: 0x1C2130)
    static let bar = Color(hex: 0x10131A)
    static let codeBg = Color(hex: 0x0F1218)
    static let border = Color(hex: 0x232838)
    static let track = Color(hex: 0x2A3042)

    // Text
    static let text = Color(hex: 0xE8EAF0)
    static let body = Color(hex: 0xC3C8D4)
    static let muted = Color(hex: 0x8A90A2)
    static let faint = Color(hex: 0x6B7186)

    // Accent (crimson) and its tints
    static let accent = Color(hex: 0xE11D48)
    static let accentText = Color(hex: 0xFB7185)
    static let accentSoft = Color(hex: 0xFDA4AF)
    static let accentTint = Color(hex: 0x1E1016)
    static let accentTintStrong = Color(hex: 0x2A1219)
    static let accentBorder = Color(hex: 0x5A1F2E)

    // Status
    static let mint = Color(hex: 0x4FD1A5)
    static let mintTint = Color(hex: 0x12261F)
    static let mintBorder = Color(hex: 0x1F4A3A)
    static let amber = Color(hex: 0xF5B04A)
    static let amberTint = Color(hex: 0x1E1A12)
    static let amberBorder = Color(hex: 0x3A2F1A)

    // Type. System faces stand in for Space Grotesk / Inter / JetBrains Mono.
    static func display(_ size: CGFloat, _ weight: Font.Weight = .bold) -> Font {
        .system(size: size, weight: weight, design: .default)
    }
    static func mono(_ size: CGFloat, _ weight: Font.Weight = .regular) -> Font {
        .system(size: size, weight: weight, design: .monospaced)
    }
}

extension Color {
    init(hex: UInt32, opacity: Double = 1) {
        self.init(.sRGB,
                  red: Double((hex >> 16) & 0xFF) / 255,
                  green: Double((hex >> 8) & 0xFF) / 255,
                  blue: Double(hex & 0xFF) / 255,
                  opacity: opacity)
    }
}

// MARK: - Building blocks

struct CardStyle: ViewModifier {
    var fill: Color = Theme.surface
    var stroke: Color = Theme.border
    var radius: CGFloat = 18
    var padding: CGFloat = 16

    func body(content: Content) -> some View {
        content
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(fill, in: RoundedRectangle(cornerRadius: radius, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: radius, style: .continuous).stroke(stroke, lineWidth: 1))
    }
}

extension View {
    func card(fill: Color = Theme.surface, stroke: Color = Theme.border, radius: CGFloat = 18, padding: CGFloat = 16) -> some View {
        modifier(CardStyle(fill: fill, stroke: stroke, radius: radius, padding: padding))
    }

    /// Dark ground behind a screen.
    func screenBackground() -> some View {
        background(Theme.ink.ignoresSafeArea())
    }

    /// Lists and Forms on the dark ground. Give rows `.listRowBackground(Theme.surface)`.
    func themedList() -> some View {
        scrollContentBackground(.hidden)
            .background(Theme.ink.ignoresSafeArea())
    }
}

/// Small uppercase label, e.g. "WORKED EXAMPLE".
struct Eyebrow: View {
    let text: String
    var color: Color = Theme.accentText
    init(_ text: String, color: Color = Theme.accentText) { self.text = text; self.color = color }
    var body: some View {
        Text(text.uppercased())
            .font(.system(size: 12, weight: .semibold))
            .tracking(1)
            .foregroundStyle(color)
    }
}

struct PrimaryButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var enabled
    var height: CGFloat = 50
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 16, weight: .semibold))
            .foregroundStyle(.white)
            .frame(maxWidth: .infinity, minHeight: height)
            .padding(.horizontal, 14)
            .background(Theme.accent.opacity(enabled ? (configuration.isPressed ? 0.8 : 1) : 0.35),
                        in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .contentShape(Rectangle())
    }
}

struct SecondaryButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var enabled
    var height: CGFloat = 50
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 15, weight: .semibold))
            .foregroundStyle(Theme.text.opacity(enabled ? 1 : 0.4))
            .frame(maxWidth: .infinity, minHeight: height)
            .padding(.horizontal, 14)
            .background(configuration.isPressed ? Theme.raised : Theme.surface,
                        in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(Theme.track, lineWidth: 1))
            .contentShape(Rectangle())
    }
}

/// Small tinted pill button, e.g. "Hint".
struct PillButtonStyle: ButtonStyle {
    var fg: Color = Theme.accentSoft
    var bg: Color = Theme.accentTint
    var stroke: Color = Theme.accentBorder
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 13, weight: .semibold))
            .foregroundStyle(fg)
            .padding(.horizontal, 12)
            .frame(minHeight: 36)
            .background(bg.opacity(configuration.isPressed ? 0.7 : 1), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).stroke(stroke, lineWidth: 1))
    }
}

extension ButtonStyle where Self == PrimaryButtonStyle {
    static var primary: PrimaryButtonStyle { PrimaryButtonStyle() }
}
extension ButtonStyle where Self == SecondaryButtonStyle {
    static var secondary: SecondaryButtonStyle { SecondaryButtonStyle() }
}
extension ButtonStyle where Self == PillButtonStyle {
    static var pill: PillButtonStyle { PillButtonStyle() }
}

/// Row of thin segments: filled up to `filled`, the rest on the track colour.
struct SegmentBar: View {
    let count: Int
    let filled: Int
    var colors: (Int) -> Color = { _ in Theme.accent }
    var body: some View {
        HStack(spacing: 4) {
            ForEach(0..<max(count, 1), id: \.self) { i in
                Capsule()
                    .fill(i < filled ? colors(i) : Theme.track)
                    .frame(height: 4)
            }
        }
    }
}

/// Text field on a dark inset.
struct InsetFieldStyle: TextFieldStyle {
    func _body(configuration: TextField<Self._Label>) -> some View {
        configuration
            .font(Theme.mono(15))
            .foregroundStyle(Theme.text)
            .padding(.horizontal, 12)
            .frame(minHeight: 44)
            .background(Theme.codeBg, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(Theme.border, lineWidth: 1))
    }
}

/// A status message box (correct / wrong / tutor).
struct Callout<Content: View>: View {
    enum Kind { case success, failure, tutor, warning }
    let kind: Kind
    @ViewBuilder var content: Content

    var body: some View {
        content
            .frame(maxWidth: .infinity, alignment: .leading)
            .card(fill: fill, stroke: stroke, radius: 14, padding: 14)
    }

    private var fill: Color {
        switch kind {
        case .success: Theme.mintTint
        case .failure, .tutor: Theme.accentTint
        case .warning: Theme.amberTint
        }
    }
    private var stroke: Color {
        switch kind {
        case .success: Theme.mintBorder
        case .failure, .tutor: Theme.accentBorder
        case .warning: Theme.amberBorder
        }
    }
}
