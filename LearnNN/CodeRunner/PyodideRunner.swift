import Foundation
import WebKit

/// Runs Python + NumPy on device via Pyodide (CPython compiled to WebAssembly) inside a
/// hidden WKWebView. First run downloads Pyodide and NumPy from the jsDelivr CDN
/// (~15 MB, then cached by WebKit). PyTorch-level work goes to Colab or the Mac instead.
@Observable
final class PyodideRunner: NSObject, WKNavigationDelegate {
    static let shared = PyodideRunner()

    struct RunResult {
        var passed: Bool
        var phase: String
        var output: String
        var error: String
    }

    enum State { case idle, loading, ready, failed(String) }

    private(set) var state: State = .idle
    private var webView: WKWebView?
    private var pageLoaded: CheckedContinuation<Void, Error>?

    private func ensureLoaded() async throws -> WKWebView {
        if let webView, case .ready = state { return webView }
        state = .loading
        let config = WKWebViewConfiguration()
        let view = WKWebView(frame: .zero, configuration: config)
        view.navigationDelegate = self
        webView = view
        guard let url = Bundle.main.url(forResource: "pyodide-runner", withExtension: "html"),
              let html = try? String(contentsOf: url, encoding: .utf8) else {
            state = .failed("pyodide-runner.html missing from bundle")
            throw URLError(.fileDoesNotExist)
        }
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            pageLoaded = cont
            view.loadHTMLString(html, baseURL: URL(string: "https://cdn.jsdelivr.net/"))
        }
        // Wait for Pyodide + NumPy to finish booting.
        _ = try await view.callAsyncJavaScript("await window.pyodideReady; return true;", contentWorld: .page)
        state = .ready
        return view
    }

    /// Warm up in the background so the first "Run" is fast.
    func preload() {
        Task { _ = try? await ensureLoaded() }
    }

    func run(code: String, tests: String?) async -> RunResult {
        do {
            let view = try await ensureLoaded()
            let raw = try await view.callAsyncJavaScript(
                "return await window.runPython(code, tests);",
                arguments: ["code": code, "tests": tests ?? ""],
                contentWorld: .page
            )
            let dict = raw as? [String: Any] ?? [:]
            return RunResult(
                passed: dict["ok"] as? Bool ?? false,
                phase: dict["phase"] as? String ?? "",
                output: dict["output"] as? String ?? "",
                error: dict["error"] as? String ?? ""
            )
        } catch {
            state = .failed(error.localizedDescription)
            webView = nil
            ErrorReporter.shared.report(error, area: "Python runner", context: ["phase": "load"], show: false)
            return RunResult(passed: false, phase: "load", output: "",
                             error: "Couldn't start Python (needs internet the first time): \(error.localizedDescription)")
        }
    }

    // MARK: WKNavigationDelegate

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        pageLoaded?.resume()
        pageLoaded = nil
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        pageLoaded?.resume(throwing: error)
        pageLoaded = nil
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        pageLoaded?.resume(throwing: error)
        pageLoaded = nil
    }
}
