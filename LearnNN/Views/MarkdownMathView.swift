import SwiftUI
import WebKit

/// Renders Markdown with LaTeX math ($...$, $$...$$) using marked + KaTeX in a WKWebView,
/// and sizes itself to its content. Libraries load from jsDelivr (cached after first use).
/// TODO: bundle KaTeX/marked locally for fully offline study.
struct MarkdownMathView: View {
    let markdown: String
    @State private var height: CGFloat = 40

    var body: some View {
        MathWebView(markdown: markdown, height: $height)
            .frame(height: height)
    }
}

private enum MathPage {
    static func html(for markdown: String, dark: Bool) -> String {
        let data = (try? JSONSerialization.data(withJSONObject: [markdown])) ?? Data("[\"\"]".utf8)
        let payload = String(data: data, encoding: .utf8) ?? "[\"\"]"
        let fg = dark ? "#f2f2f7" : "#1c1c1e"
        let codeBg = dark ? "#2c2c2e" : "#f2f2f7"
        return """
        <!DOCTYPE html><html><head><meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
        <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.19.1/dist/katex.min.css">
        <script src="https://cdn.jsdelivr.net/npm/katex@0.19.1/dist/katex.min.js"></script>
        <style>
          html,body{margin:0;padding:0;background:transparent;}
          body{font:-apple-system-body;font-family:-apple-system,system-ui;color:\(fg);line-height:1.45;}
          #c > :first-child{margin-top:0} #c > :last-child{margin-bottom:0}
          pre,code{font-family:ui-monospace,Menlo,monospace;font-size:0.9em;background:\(codeBg);border-radius:6px;}
          code{padding:1px 4px} pre{padding:10px;overflow-x:auto} pre code{padding:0;background:none}
          .katex-display{overflow-x:auto;overflow-y:hidden;padding:2px 0}
        </style></head><body><div id="c"></div>
        <script type="module">
          import { marked } from "https://cdn.jsdelivr.net/npm/marked@18.4.1/+esm";
          const src = \(payload)[0];
          // Pull math out before Markdown parsing so marked doesn't mangle \\ and _.
          const math = [];
          const stash = (tex, display) => { math.push({tex, display}); return `@@MATH${math.length - 1}@@`; };
          let text = src
            .replace(/\\$\\$([\\s\\S]+?)\\$\\$/g, (_, t) => stash(t, true))
            .replace(/\\$([^\\$\\n]+?)\\$/g, (_, t) => stash(t, false));
          let html = marked.parse(text);
          html = html.replace(/@@MATH(\\d+)@@/g, (_, i) => {
            const m = math[+i];
            try { return katex.renderToString(m.tex, {displayMode: m.display, throwOnError: false}); }
            catch (e) { return m.tex; }
          });
          const c = document.getElementById("c");
          c.innerHTML = html;
          const report = () => window.webkit.messageHandlers.height.postMessage(c.scrollHeight);
          new ResizeObserver(report).observe(c);
          report();
        </script></body></html>
        """
    }
}

private final class MathCoordinator: NSObject, WKScriptMessageHandler {
    var height: Binding<CGFloat>
    var lastKey = ""
    init(height: Binding<CGFloat>) { self.height = height }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        if let h = message.body as? Double { height.wrappedValue = max(20, CGFloat(h) + 4) }
        else if let h = message.body as? Int { height.wrappedValue = max(20, CGFloat(h) + 4) }
    }
}

private func makeMathWebView(_ coordinator: MathCoordinator) -> WKWebView {
    let config = WKWebViewConfiguration()
    config.userContentController.add(coordinator, name: "height")
    let view = WKWebView(frame: .zero, configuration: config)
    #if os(iOS)
    view.isOpaque = false
    view.backgroundColor = .clear
    view.scrollView.isScrollEnabled = false
    #else
    view.setValue(false, forKey: "drawsBackground")
    #endif
    return view
}

private func loadIfNeeded(_ view: WKWebView, _ coordinator: MathCoordinator, markdown: String, dark: Bool) {
    let key = "\(dark)|\(markdown)"
    guard key != coordinator.lastKey else { return }
    coordinator.lastKey = key
    view.loadHTMLString(MathPage.html(for: markdown, dark: dark), baseURL: URL(string: "https://cdn.jsdelivr.net/"))
}

#if os(iOS)
private struct MathWebView: UIViewRepresentable {
    let markdown: String
    @Binding var height: CGFloat
    @Environment(\.colorScheme) private var scheme

    func makeCoordinator() -> MathCoordinator { MathCoordinator(height: $height) }
    func makeUIView(context: Context) -> WKWebView { makeMathWebView(context.coordinator) }
    func updateUIView(_ view: WKWebView, context: Context) {
        loadIfNeeded(view, context.coordinator, markdown: markdown, dark: scheme == .dark)
    }
}
#else
private struct MathWebView: NSViewRepresentable {
    let markdown: String
    @Binding var height: CGFloat
    @Environment(\.colorScheme) private var scheme

    func makeCoordinator() -> MathCoordinator { MathCoordinator(height: $height) }
    func makeNSView(context: Context) -> WKWebView { makeMathWebView(context.coordinator) }
    func updateNSView(_ view: WKWebView, context: Context) {
        loadIfNeeded(view, context.coordinator, markdown: markdown, dark: scheme == .dark)
    }
}
#endif
