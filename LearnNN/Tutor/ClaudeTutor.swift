import Foundation

/// Hints-only AI tutor using the Claude Messages API over plain HTTPS.
/// (There's no official Swift SDK, so this is a raw REST call.)
/// Guardrail: the system prompt forbids giving final answers or full code; the app also
/// only calls it for hints and for feedback on self-explanations.
struct ClaudeTutor {
    static let defaultModel = "claude-opus-5-5"
    static let modelDefaultsKey = "tutorModel"

    enum TutorError: LocalizedError {
        case noAPIKey, http(Int, String), refused, empty

        var errorDescription: String? {
            switch self {
            case .noAPIKey: "Add your Anthropic API key in Settings to use the tutor."
            case .http(let code, let body): "Claude API error \(code): \(body.prefix(300))"
            case .refused: "The tutor declined this request."
            case .empty: "The tutor sent an empty reply."
            }
        }
    }

    struct ExplanationReview {
        var passed: Bool
        var feedback: String
    }

    var apiKey: String? = KeychainStore.read()
    var model: String = UserDefaults.standard.string(forKey: ClaudeTutor.modelDefaultsKey) ?? ClaudeTutor.defaultModel

    var isConfigured: Bool { !(apiKey ?? "").isEmpty }

    private static let systemPrompt = """
    You are a Socratic tutor inside a personal study app for someone learning machine learning \
    from NumPy up to Transformers (math and code).
    Rules you must always follow:
    - Never give the final answer, the final numeric result, or complete working code.
    - Give one small, concrete nudge at a time: point to the concept, the next step, or the bug's location.
    - If earlier hints were already given, go one level more specific than the last one, but still stop short of the answer.
    - Use Markdown; write math in LaTeX with $...$ or $$...$$.
    - Keep replies under 120 words.
    """

    /// One progressively more specific hint for a problem.
    func hint(for problem: Problem, topicTitle: String, attempt: String, previousHints: [String]) async throws -> String {
        var text = "Topic: \(topicTitle)\n\nProblem:\n\(problem.prompt)\n"
        if let code = problem.starterCode, problem.kind == .code { text += "\nStarter code:\n```python\n\(code)\n```\n" }
        if !attempt.isEmpty { text += "\nMy current attempt:\n\(attempt)\n" }
        if !previousHints.isEmpty {
            text += "\nHints I've already had:\n" + previousHints.enumerated().map { "\($0.offset + 1). \($0.element)" }.joined(separator: "\n")
        }
        text += "\n\nGive me the next hint."
        return try await send(user: text, maxTokens: 1024)
    }

    /// Checks a typed self-explanation against a rubric. Feedback names gaps without supplying the missing content.
    func review(explanation: String, prompt: String, rubric: [String], topicTitle: String) async throws -> ExplanationReview {
        let text = """
        Topic: \(topicTitle)
        Explain-it prompt: \(prompt)
        Rubric (a good explanation covers all of these):
        \(rubric.map { "- \($0)" }.joined(separator: "\n"))

        My explanation:
        \(explanation)

        Grade my explanation against the rubric. Start your reply with exactly one line, \
        either "VERDICT: PASS" or "VERDICT: REVISE". Then, in under 120 words, say what is solid and \
        which rubric points are missing or wrong, phrased as questions that make me think, without \
        writing the missing explanation for me.
        """
        let reply = try await send(user: text, maxTokens: 1024)
        let firstLine = reply.split(separator: "\n", maxSplits: 1).first.map(String.init) ?? ""
        let passed = firstLine.uppercased().contains("PASS")
        let body = reply.split(separator: "\n", maxSplits: 1).dropFirst().first.map(String.init) ?? reply
        return ExplanationReview(passed: passed, feedback: body.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    private static let feedSystemPrompt = """
    You are a friendly tutor inside a personal study app for someone learning machine learning \
    from NumPy up to Transformers. They are looking at a short feed card and have a question about it.
    - Explain clearly and concretely, with a tiny example when it helps.
    - If the card is a quiz they haven't answered yet, do not say which option is correct; give a nudge instead.
    - Use Markdown; write math in LaTeX with $...$ or $$...$$.
    - Keep replies under 150 words.
    """

    /// A question about a feed card. Explains freely, except it won't give away an unanswered quiz.
    func ask(aboutCard card: String, question: String, hideAnswer: Bool) async throws -> String {
        var text = "The card:\n\(card)\n"
        if hideAnswer { text += "\n(This quiz is not answered yet: don't reveal the correct option.)\n" }
        text += "\nMy question: \(question)"
        return try await send(user: text, maxTokens: 1024, system: Self.feedSystemPrompt)
    }

    // MARK: - HTTP

    /// `outputFormat` is passed as `output_config.format` (e.g. a json_schema) for structured replies.
    func send(user: String, maxTokens: Int, system: String? = nil, outputFormat: [String: Any]? = nil) async throws -> String {
        guard let apiKey, !apiKey.isEmpty else { throw TutorError.noAPIKey }

        var body: [String: Any] = [
            "model": model,
            "max_tokens": maxTokens,
            "system": system ?? Self.systemPrompt,
            "messages": [["role": "user", "content": user]],
            // Hints are short; low effort keeps them fast and cheap.
            "output_config": ["effort": "low"],
        ]
        if let outputFormat {
            // Writing new feed cards needs more care than a hint: accuracy matters.
            body["output_config"] = ["effort": "medium", "format": outputFormat]
        }
        var request = URLRequest(url: URL(string: "https://api.anthropic.com/v1/messages")!)
        request.httpMethod = "POST"
        request.timeoutInterval = 120
        request.setValue(apiKey, forHTTPHeaderField: "x-api-key")
        request.setValue("2026-10-21", forHTTPHeaderField: "anthropic-version")
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        // Server-side fallback: if a safety classifier declines, the API retries on a
        // fallback model inside the same call. Only some models accept it.
        if Self.supportsFallbacks(model) {
            body["fallbacks"] = "default"
            request.setValue("server-side-fallback-2026-07-01", forHTTPHeaderField: "anthropic-beta")
        }
        request.httpBody = try JSONSerialization.data(withJSONObject: body)

        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard status == 200 else {
            throw TutorError.http(status, String(data: data, encoding: .utf8) ?? "")
        }
        let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] ?? [:]
        if json["stop_reason"] as? String == "refusal" { throw TutorError.refused }
        let blocks = json["content"] as? [[String: Any]] ?? []
        let text = blocks
            .filter { $0["type"] as? String == "text" }
            .compactMap { $0["text"] as? String }
            .joined(separator: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { throw TutorError.empty }
        return text
    }

    private static func supportsFallbacks(_ model: String) -> Bool {
        ["claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"].contains(model)
    }
}
