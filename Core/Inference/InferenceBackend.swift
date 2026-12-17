import Foundation

struct BackendCapabilities: Sendable {
    let text: Bool
    let image: Bool
    let audio: Bool
    let streaming: Bool
    /// The loaded model was trained to answer typed questions (its GGUF names a decision type).
    var decisions = false
}

struct BackendMetrics: Sendable {
    let loadedModel: String?
    let modelLoadMilliseconds: Double?
    let computeBackend: String?
    let multiTokenPredictionEnabled: Bool
    /// Prompt and reply together must fit in this many tokens; nil when no model is loaded.
    var contextTokens: Int?
    /// Name of the LoRA adapter applied to the loaded model; nil when none.
    var adapter: String?
}

protocol InferenceBackend: Sendable {
    var identifier: String { get }

    func loadModel(configuration: ModelConfiguration) async throws
    func unloadModel() async
    func generate(request: InferenceRequest) async throws -> AsyncThrowingStream<InferenceChunk, Error>
    /// Answers a typed question from one forward pass, without generating text.
    func decide(request: DecisionRequest) async throws -> DecisionResult
    func capabilities() async -> BackendCapabilities
    func metrics() async -> BackendMetrics
}

extension InferenceBackend {
    func decide(request: DecisionRequest) async throws -> DecisionResult {
        throw InferenceError.backendUnavailable("The \(identifier) backend cannot answer decision questions. Load a GGUF model.")
    }
}
