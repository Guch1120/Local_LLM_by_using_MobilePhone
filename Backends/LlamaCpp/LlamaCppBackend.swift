import Foundation
import llama

/// llama.cpp backend for GGUF models, with image input through libmtmd when a
/// multimodal projector (mmproj) is installed next to the model.
///
/// LiteRT-LM 0.17.1 cannot run the Gemma 4 vision encoder on iOS, so this backend
/// provides image understanding on the Metal GPU.
actor LlamaCppBackend: InferenceBackend {
    nonisolated let identifier = "llama.cpp"

    private var runtime: LlamaRuntime?
    private var loadedModel: String?
    private var loadedAdapter: String?
    private var modelLoadMilliseconds: Double?

    func loadModel(configuration: ModelConfiguration) async throws {
        guard configuration.fileURL.pathExtension.lowercased() == "gguf" else {
            throw InferenceError.backendUnavailable("llama.cpp requires a .gguf model file.")
        }
        await unloadModel()
        let start = Date()
        let config = configuration
        // Loading maps several gigabytes and compiles Metal kernels; keep it off the actor.
        runtime = try await Task.detached(priority: .userInitiated) {
            try LlamaRuntime(
                modelPath: config.fileURL.path,
                projectorPath: config.projectorURL?.path,
                adapterPath: config.adapterURL?.path,
                contextTokens: config.contextTokens
            )
        }.value
        loadedModel = configuration.id
        loadedAdapter = configuration.adapterName
        modelLoadMilliseconds = Date().timeIntervalSince(start) * 1000
    }

    func unloadModel() async {
        runtime = nil
        loadedModel = nil
        loadedAdapter = nil
        modelLoadMilliseconds = nil
    }

    func generate(request: InferenceRequest) async throws -> AsyncThrowingStream<InferenceChunk, Error> {
        guard let runtime, loadedModel == request.model else { throw InferenceError.modelNotLoaded }
        guard !runtime.readsWholePrompt else {
            throw InferenceError.backendUnavailable(
                "This is a decision model: it answers typed questions (POST /v1/systemone, or the Play tab) and cannot write text."
            )
        }
        let parts = request.messages.flatMap(\.parts)
        if parts.contains(where: { if case .image = $0 { return true }; return false }) && !runtime.supportsVision {
            throw InferenceError.unsupportedModality("image")
        }
        if parts.contains(where: { if case .audio = $0 { return true }; return false }) && !runtime.supportsAudio {
            throw InferenceError.unsupportedModality("audio")
        }
        return AsyncThrowingStream { continuation in
            let task = Task.detached(priority: .userInitiated) {
                do {
                    let result = try runtime.generate(
                        request: request,
                        onLogprob: { continuation.yield(InferenceChunk(text: "", logprob: $0)) },
                        emit: { text in
                            continuation.yield(InferenceChunk(text: text))
                            return !Task.isCancelled
                        }
                    )
                    continuation.yield(InferenceChunk(
                        text: "",
                        finishReason: result.reachedLimit ? "length" : "stop",
                        usage: TokenUsage(
                            promptTokens: result.promptTokens,
                            completionTokens: result.completionTokens,
                            cachedTokens: result.reusedPositions
                        )
                    ))
                    continuation.finish()
                } catch let LlamaError.promptTooLong(tokens, limit) {
                    // A client can react to this (shorten the history), so it gets its own error type.
                    continuation.finish(throwing: InferenceError.contextLengthExceeded(promptTokens: tokens, contextTokens: limit))
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    func decide(request: DecisionRequest) async throws -> DecisionResult {
        guard let runtime, loadedModel == request.model else { throw InferenceError.modelNotLoaded }
        if !request.images.isEmpty, !runtime.supportsVision { throw InferenceError.unsupportedModality("image") }
        // The forward pass blocks its thread for as long as it runs; keep it off the actor.
        return try await Task.detached(priority: .userInitiated) {
            do {
                return try runtime.decide(request)
            } catch let LlamaError.promptTooLong(tokens, limit) {
                throw InferenceError.contextLengthExceeded(promptTokens: tokens, contextTokens: limit)
            }
        }.value
    }

    func capabilities() async -> BackendCapabilities {
        BackendCapabilities(
            text: true, image: runtime?.supportsVision ?? true, audio: runtime?.supportsAudio ?? false, streaming: true,
            decisions: runtime?.isDecisionModel ?? false
        )
    }

    func metrics() async -> BackendMetrics {
        BackendMetrics(
            loadedModel: loadedModel,
            modelLoadMilliseconds: modelLoadMilliseconds,
            computeBackend: runtime == nil ? nil : "metal",
            multiTokenPredictionEnabled: false,
            contextTokens: runtime?.contextSize,
            adapter: loadedAdapter ?? runtime?.adapterName
        )
    }
}

enum LlamaError: Error, LocalizedError {
    /// The load failures carry llama.cpp's own last warnings and errors, when it logged any.
    case modelLoadFailed(String?)
    case contextInitFailed(String?)
    case projectorLoadFailed(String?)
    case adapterLoadFailed(String?)
    case mediaDecodeFailed
    case tokenizeFailed(Int32)
    case promptTooLong(Int, Int)
    case decodeFailed(Int32)

    var errorDescription: String? {
        switch self {
        case let .modelLoadFailed(reason):
            return Self.describe("llama.cpp could not load the GGUF model.", reason)
        case let .contextInitFailed(reason):
            return Self.describe("llama.cpp could not create an inference context.", reason)
        case let .projectorLoadFailed(reason):
            return Self.describe("llama.cpp could not load the multimodal projector (mmproj).", reason)
        case let .adapterLoadFailed(reason):
            return Self.describe("llama.cpp could not load the LoRA adapter.", reason)
        case .mediaDecodeFailed: return "The image or audio clip could not be decoded (images: JPEG/PNG; audio: WAV, MP3 or FLAC)."
        case let .tokenizeFailed(code): return "Prompt tokenization failed (\(code))."
        case let .promptTooLong(tokens, limit):
            return "The prompt needs \(tokens) tokens, but the context holds \(limit). Shorten it or raise the context length."
        case let .decodeFailed(code): return "llama.cpp decoding failed (\(code))."
        }
    }

    private static func describe(_ message: String, _ reason: String?) -> String {
        reason.map { "\(message) \($0)" } ?? message
    }
}

/// Keeps llama.cpp's most recent warnings and errors so a failed load can report its cause.
/// llama.cpp writes them only to stderr, which nobody sees on a device without a debugger.
enum LlamaLogCapture {
    private static let lock = NSLock()
    private static var lines: [String] = []
    private static var pending = ""
    private static var pendingLevel = GGML_LOG_LEVEL_NONE
    private static let capacity = 8

    /// Routes llama.cpp and mtmd logging through the capture.
    static let install: Void = {
        let callback: ggml_log_callback = { level, text, _ in
            guard let text else { return }
            LlamaLogCapture.handle(level: level, text: text)
        }
        llama_log_set(callback, nil)
        mtmd_helper_log_set(callback, nil)
    }()

    static func reset() {
        lock.lock()
        defer { lock.unlock() }
        lines.removeAll()
        pending = ""
    }

    /// The last captured warnings and errors, oldest first, or nil if there were none.
    static func summary() -> String? {
        lock.lock()
        defer { lock.unlock() }
        return lines.isEmpty ? nil : String(lines.suffix(3).joined(separator: " | ").prefix(600))
    }

    private static func handle(level: ggml_log_level, text: UnsafePointer<CChar>) {
        lock.lock()
        defer { lock.unlock() }
        // GGML_LOG_LEVEL_CONT continues the previous message and keeps its level.
        if level.rawValue != GGML_LOG_LEVEL_CONT.rawValue { pendingLevel = level }
        // Debug messages include the prompt text, which must stay out of logs; everything else
        // still goes to stderr.
        guard pendingLevel.rawValue != GGML_LOG_LEVEL_DEBUG.rawValue else { return }
        fputs(text, stderr)
        let keep = pendingLevel.rawValue == GGML_LOG_LEVEL_WARN.rawValue
            || pendingLevel.rawValue == GGML_LOG_LEVEL_ERROR.rawValue
        guard keep else { return }
        pending += String(cString: text)
        while let newline = pending.firstIndex(of: "\n") {
            let line = pending[..<newline].trimmingCharacters(in: .whitespaces)
            pending = String(pending[pending.index(after: newline)...])
            if !line.isEmpty { lines.append(line) }
        }
        if lines.count > capacity { lines.removeFirst(lines.count - capacity) }
    }
}

/// Owns the llama.cpp model, context and optional mtmd context.
/// Only one generation runs at a time (InferenceService enforces this).
final class LlamaRuntime: @unchecked Sendable {
    let model: OpaquePointer
    let context: OpaquePointer
    let vocab: OpaquePointer
    let multimodal: OpaquePointer?
    let batchSize: Int32
    let contextSize: Int
    /// File name of the LoRA adapter applied to this model, if any.
    let adapterName: String?
    /// `<arch>.decision.type` of the GGUF, nil for an ordinary language model.
    let decisionType: String?
    /// Attends in both directions (LiquidAI d1): the prompt must be evaluated in one batch and no text can be generated.
    let readsWholePrompt: Bool
    /// What the KV cache holds, so a request that continues the previous conversation only evaluates
    /// what is new. `LLAMA_PROMPT_CACHE=0` or the launch argument `-llamaPromptCache 0` turns it off (to measure what it saves).
    var promptCache = PromptCache()
    /// Token ids of decision prompts by picture size and prompt, for the Neural Engine path (see neuralEngineSequence).
    var neuralEngineSequences: [String: [Int32]] = [:]
    private let promptCacheEnabled = ProcessInfo.processInfo.environment["LLAMA_PROMPT_CACHE"] != "0"
        && UserDefaults.standard.string(forKey: "llamaPromptCache") != "0"
    private let chatTemplate: String?
    private let usesGemma4Template: Bool
    private let isLFM3: Bool
    /// LFM3's GGUF sets add_bos_token to false while its template starts with the BOS token, and the ChatML
    /// fallback that llama.cpp picks for it does not write one, so the app writes it.
    private let promptPrefix: String

    var supportsVision: Bool { multimodal.map { mtmd_support_vision($0) } ?? false }
    /// Audio needs a projector with an audio encoder (Gemma 4's mmproj has one).
    var supportsAudio: Bool { multimodal.map { mtmd_support_audio($0) } ?? false }

    private static let backendInit: Void = {
        _ = LlamaLogCapture.install
        llama_backend_init()
    }()

    init(modelPath: String, projectorPath: String?, adapterPath: String? = nil, contextTokens: Int) throws {
        _ = Self.backendInit
        LlamaLogCapture.reset()
        var modelParams = llama_model_default_params()
        // All layers on the GPU by default. A model that does not fit in the GPU's memory (Gemma 4 E4B on an
        // 8 GB iPhone) can keep some layers on the CPU: the launch argument `-llamaGpuLayers N` sets N.
        // A launch argument arrives as a string, so it is read as one and converted.
        let gpuLayerOverride = UserDefaults.standard.string(forKey: "llamaGpuLayers").flatMap { Int($0) }
        modelParams.n_gpu_layers = Int32(gpuLayerOverride ?? 999)
        guard let model = llama_model_load_from_file(modelPath, modelParams) else {
            throw LlamaError.modelLoadFailed(LlamaLogCapture.summary())
        }
        let architecture = Self.metadata(model, "general.architecture") ?? ""
        let decisionType = Self.metadata(model, "\(architecture).decision.type")
        let readsWholePrompt = Self.metadata(model, "\(architecture).attention.causal") == "false"
        let threads = Int32(max(2, min(6, ProcessInfo.processInfo.activeProcessorCount - 2)))
        var contextParams = llama_context_default_params()
        contextParams.n_ctx = UInt32(contextTokens)
        // An image's tokens are decoded in one batch, so a larger image budget needs a larger batch.
        let imageBudget = ["llamaImageMinTokens", "llamaImageMaxTokens"]
            .compactMap { UserDefaults.standard.string(forKey: $0).flatMap { Int($0) } }.max() ?? 0
        var batch = UInt32(max(512, imageBudget + 64))
        if readsWholePrompt {
            // State, images and question share one batch, and there is no conversation to leave room for.
            batch = 2048
            contextParams.n_ctx = batch
            contextParams.n_outputs_max = 16
        }
        contextParams.n_batch = batch
        contextParams.n_ubatch = batch
        contextParams.n_threads = threads
        contextParams.n_threads_batch = threads
        guard let context = llama_init_from_model(model, contextParams) else {
            llama_model_free(model)
            throw LlamaError.contextInitFailed(LlamaLogCapture.summary())
        }
        do {
            adapterName = try Self.applyAdapter(configuredPath: adapterPath, to: model, context: context, modelPath: modelPath)
        } catch {
            llama_free(context)
            llama_model_free(model)
            throw error
        }
        var multimodal: OpaquePointer?
        if let projectorPath {
            var mtmdParams = mtmd_context_params_default()
            mtmdParams.use_gpu = true
            mtmdParams.n_threads = threads
            mtmdParams.print_timings = false
            // The projector's own limits apply unless launch arguments set them. Gemma 4 allows 40 to 280
            // tokens per image though the model accepts up to 1120. A photo that is small at native size
            // is enlarged to reach the minimum: `-llamaImageMinTokens N`, `-llamaImageMaxTokens N`.
            if let value = UserDefaults.standard.string(forKey: "llamaImageMinTokens").flatMap({ Int32($0) }) {
                mtmdParams.image_min_tokens = value
            }
            // LFM3-VL's projector has no practical limit (16.7 M pixels), so a 960x1280 photo costs 1,221 tokens.
            // Capping it at 280 was as accurate on VSR, RoboSpatial and ERQA at a quarter of the time
            // (docs/2026-11-26-lfm3-vl-evaluation.md), so that is the default; a launch argument wins.
            // Decision models look at every screen of a game, so they get about the same budget.
            let architectureCap: Int32? = architecture == "lfm3" || decisionType != nil ? 280 : nil
            if let value = UserDefaults.standard.string(forKey: "llamaImageMaxTokens").flatMap({ Int32($0) }) ?? architectureCap {
                mtmdParams.image_max_tokens = value
            }
            guard let created = mtmd_init_from_file(projectorPath, model, mtmdParams) else {
                llama_free(context)
                llama_model_free(model)
                throw LlamaError.projectorLoadFailed(LlamaLogCapture.summary())
            }
            multimodal = created
        }
        self.model = model
        self.context = context
        self.vocab = llama_model_get_vocab(model)
        self.multimodal = multimodal
        self.batchSize = Int32(llama_n_batch(context))
        self.contextSize = Int(llama_n_ctx(context))
        self.chatTemplate = llama_model_chat_template(model, nil).map { String(cString: $0) }
        self.decisionType = decisionType
        self.readsWholePrompt = readsWholePrompt
        self.usesGemma4Template = architecture == "gemma4"
        self.isLFM3 = architecture == "lfm3"
        self.promptPrefix = isLFM3 ? "<|startoftext|>" : ""
    }

    static func metadata(_ model: OpaquePointer, _ key: String, capacity: Int = 256) -> String? {
        var buffer = [CChar](repeating: 0, count: capacity)
        guard llama_model_meta_val_str(model, key, &buffer, buffer.count) >= 0 else { return nil }
        return String(cString: buffer)
    }

    /// Gemma 4's chat template is written out in `GemmaPromptFormatter`; every other model
    /// uses the template stored in its GGUF file.
    func formatPrompt(_ messages: [InferenceMessage], enableThinking: Bool?) -> (prompt: String, media: [Data]) {
        if usesGemma4Template {
            return GemmaPromptFormatter.format(messages, mediaMarker: mediaMarker, enableThinking: enableThinking)
        }
        // LFM3's template expects either an open or closed <think> block after the assistant header;
        // leaving it empty degrades first-token probabilities and can trigger an immediate EOG.
        let effectiveThinking = isLFM3 ? (enableThinking ?? false) : enableThinking
        let formatted = TemplatePromptFormatter.format(
            messages, template: chatTemplate, mediaMarker: mediaMarker, enableThinking: effectiveThinking
        )
        return (promptPrefix + formatted.prompt, formatted.media)
    }

    deinit {
        if let multimodal { mtmd_free(multimodal) }
        llama_free(context)
        llama_model_free(model)
    }

    struct GenerationResult {
        /// True when the output was cut off by the token limit instead of ending by itself.
        let reachedLimit: Bool
        let promptTokens: Int
        let completionTokens: Int
        /// Prompt positions that were already in the KV cache and did not have to be evaluated.
        let reusedPositions: Int
    }

    /// Runs one completion. `emit` receives decoded text and returns false to stop early.
    func generate(
        request: InferenceRequest,
        onLogprob: (TokenLogprob) -> Void = { _ in },
        emit: (String) -> Bool
    ) throws -> GenerationResult {
        let (prompt, media) = formatPrompt(request.messages, enableThinking: request.enableThinking)
        let evaluation = try evaluate(prompt: prompt, media: media)
        let nPast = evaluation.nextPosition

        let sampler = Self.makeSampler(temperature: request.temperature)
        defer { llama_sampler_free(sampler) }
        var decoder = UTF8StreamDecoder()
        let budget = min(request.maxTokens, contextSize - Int(nPast))
        var reachedLimit = true
        var generatedTokens: [Int32] = []
        let promptTokens = evaluation.promptTokens
        func finish(limit: Bool) -> GenerationResult {
            // The generated tokens are in the KV cache now, so the next turn can keep them.
            promptCache.store(prompt: evaluation.segments, generated: generatedTokens)
            return GenerationResult(
                reachedLimit: limit,
                promptTokens: promptTokens,
                completionTokens: generatedTokens.count,
                reusedPositions: evaluation.reusedPositions
            )
        }
        for _ in 0..<max(0, budget) {
            let token = llama_sampler_sample(sampler, context, -1)
            if let topCount = request.topLogprobs, let logprob = tokenLogprob(chosen: token, count: topCount) {
                onLogprob(logprob)
            }
            if llama_vocab_is_eog(vocab, token) {
                reachedLimit = false
                break
            }
            generatedTokens.append(token)
            if let text = decoder.append(piece(for: token)), !text.isEmpty, !emit(text) {
                // Stopped early: the last token was sampled but not decoded, so it is not in the cache.
                generatedTokens.removeLast()
                return finish(limit: false)
            }
            var next = token
            let status = llama_decode(context, llama_batch_get_one(&next, 1))
            if status != 0 {
                promptCache.reset()
                throw LlamaError.decodeFailed(status)
            }
        }
        if let rest = decoder.flush(), !rest.isEmpty { _ = emit(rest) }
        return finish(limit: reachedLimit)
    }

    /// The probability of the token that was just sampled and of the `count` most likely ones, from the logits
    /// of the position it was sampled at. Read before the token is decoded: decoding overwrites the logits.
    private func tokenLogprob(chosen: llama_token, count: Int) -> TokenLogprob? {
        guard count >= 0, let pointer = llama_get_logits_ith(context, -1) else { return nil }
        let vocabularySize = Int(llama_vocab_n_tokens(vocab))
        let logits = UnsafeBufferPointer(start: pointer, count: vocabularySize)
        let result = LogprobMath.topLogprobs(logits: logits, chosen: Int(chosen), count: count)
        func text(_ id: Int) -> String { String(decoding: piece(for: llama_token(id)), as: UTF8.self) }
        return TokenLogprob(
            token: text(Int(chosen)),
            logprob: result.chosen,
            top: result.top.map { TokenLogprob.Candidate(token: text($0.id), logprob: $0.logprob) }
        )
    }

    struct Evaluation {
        /// The prompt as segments, in the form the cache compares.
        let segments: [PromptSegment]
        let nextPosition: Int32
        let promptTokens: Int
        let reusedPositions: Int
    }

    /// Evaluates the prompt, skipping the start that the KV cache already holds.
    func evaluate(prompt: String, media: [Data], addSpecial: Bool = true) throws -> Evaluation {
        let memory = llama_get_memory(context)
        let chunks = try tokenize(prompt: prompt, media: media, addSpecial: addSpecial)
        defer { if let chunks = chunks.handle { mtmd_input_chunks_free(chunks) } }
        let segments = chunks.segments
        let needed = segments.reduce(0) { $0 + $1.tokenCount }
        guard needed < contextSize else { throw LlamaError.promptTooLong(needed, contextSize) }

        let reuse = promptCacheEnabled ? promptCache.reuse(for: segments) : PromptCache.Reuse(keptPositions: 0, resumeSegment: 0, resumeTokenOffset: 0)
        if reuse.keptPositions == 0 {
            llama_memory_clear(memory, true)
        } else if !llama_memory_seq_rm(memory, 0, llama_pos(reuse.keptPositions), -1) {
            // The cache could not drop the tail (a sliding-window cache can refuse); start over.
            llama_memory_clear(memory, true)
            return try evaluateFromStart(chunks: chunks, segments: segments)
        }

        var position = llama_pos(reuse.keptPositions)
        for index in reuse.resumeSegment..<segments.count {
            let isLast = index == segments.count - 1
            switch segments[index] {
            case let .text(tokens):
                let offset = index == reuse.resumeSegment ? reuse.resumeTokenOffset : 0
                position = try decodeText(Array(tokens[offset...]), from: position, wantLogits: isLast)
            case .media:
                guard let multimodal, let chunk = chunks.chunk(at: index) else { throw LlamaError.decodeFailed(-1) }
                var newPosition: llama_pos = position
                let status = mtmd_helper_eval_chunk_single(multimodal, context, chunk, position, 0, batchSize, isLast, &newPosition)
                guard status == 0 else { promptCache.reset(); throw LlamaError.decodeFailed(status) }
                position = newPosition
            }
        }
        return Evaluation(segments: segments, nextPosition: position, promptTokens: needed, reusedPositions: reuse.keptPositions)
    }

    private func evaluateFromStart(chunks: TokenizedPrompt, segments: [PromptSegment]) throws -> Evaluation {
        var position: llama_pos = 0
        for (index, segment) in segments.enumerated() {
            let isLast = index == segments.count - 1
            switch segment {
            case let .text(tokens):
                position = try decodeText(tokens, from: position, wantLogits: isLast)
            case .media:
                guard let multimodal, let chunk = chunks.chunk(at: index) else { throw LlamaError.decodeFailed(-1) }
                var newPosition: llama_pos = position
                let status = mtmd_helper_eval_chunk_single(multimodal, context, chunk, position, 0, batchSize, isLast, &newPosition)
                guard status == 0 else { promptCache.reset(); throw LlamaError.decodeFailed(status) }
                position = newPosition
            }
        }
        return Evaluation(segments: segments, nextPosition: position, promptTokens: segments.reduce(0) { $0 + $1.tokenCount }, reusedPositions: 0)
    }

    private func decodeText(_ tokens: [Int32], from start: llama_pos, wantLogits: Bool) throws -> llama_pos {
        var position = start
        var offset = 0
        var batchTokens = tokens
        while offset < batchTokens.count {
            let length = min(Int(batchSize), batchTokens.count - offset)
            var batch = batchTokens.withUnsafeMutableBufferPointer { buffer in
                llama_batch_get_one(buffer.baseAddress! + offset, Int32(length))
            }
            // llama_batch_get_one numbers positions from the cache's end; set them explicitly so a
            // resumed text run lands where it should.
            let positions = (0..<length).map { position + llama_pos($0) }
            var positionsCopy = positions
            let status: Int32 = positionsCopy.withUnsafeMutableBufferPointer { positionBuffer in
                batch.pos = positionBuffer.baseAddress
                return batchTokens.withUnsafeMutableBufferPointer { tokenBuffer in
                    batch.token = tokenBuffer.baseAddress! + offset
                    return llama_decode(context, batch)
                }
            }
            if status != 0 { promptCache.reset(); throw LlamaError.decodeFailed(status) }
            position += llama_pos(length)
            offset += length
        }
        return position
    }

    var mediaMarker: String {
        multimodal.flatMap { mtmd_get_marker($0) }.map { String(cString: $0) } ?? String(cString: mtmd_default_marker())
    }

    /// The prompt split into text runs and media, with the mtmd chunks kept alive for evaluation.
    struct TokenizedPrompt {
        let handle: OpaquePointer?
        let segments: [PromptSegment]

        func chunk(at index: Int) -> OpaquePointer? {
            guard let handle else { return nil }
            return mtmd_input_chunks_get(handle, index)
        }
    }

    /// `media` holds image and audio files in prompt order; mtmd tells them apart by their bytes.
    func tokenize(prompt: String, media: [Data], addSpecial: Bool = true) throws -> TokenizedPrompt {
        guard let multimodal else {
            // Text only: one run of tokens.
            let utf8Count = Int32(prompt.utf8.count)
            var tokens = [llama_token](repeating: 0, count: Int(utf8Count) + 16)
            let count = llama_tokenize(vocab, prompt, utf8Count, &tokens, Int32(tokens.count), addSpecial, true)
            guard count >= 0 else { throw LlamaError.tokenizeFailed(count) }
            return TokenizedPrompt(handle: nil, segments: [.text(Array(tokens.prefix(Int(count))))])
        }
        var bitmaps: [OpaquePointer?] = []
        defer { bitmaps.forEach { if let bitmap = $0 { mtmd_bitmap_free(bitmap) } } }
        for item in media {
            let wrapper = item.withUnsafeBytes { raw in
                mtmd_helper_bitmap_init_from_buf(
                    multimodal,
                    raw.bindMemory(to: UInt8.self).baseAddress,
                    raw.count,
                    false,
                    mtmd_helper_init_opt_default()
                )
            }
            if let video = wrapper.video_ctx { mtmd_helper_video_free(video) }
            guard let bitmap = wrapper.bitmap else { throw LlamaError.mediaDecodeFailed }
            bitmaps.append(bitmap)
        }

        guard let chunks = mtmd_input_chunks_init() else { throw LlamaError.tokenizeFailed(-1) }
        let status: Int32 = prompt.withCString { cString in
            var text = mtmd_input_text(text: cString, text_len: strlen(cString), add_special: addSpecial, parse_special: true)
            return bitmaps.withUnsafeMutableBufferPointer { buffer in
                mtmd_tokenize(multimodal, chunks, &text, buffer.baseAddress, buffer.count)
            }
        }
        guard status == 0 else {
            mtmd_input_chunks_free(chunks)
            throw LlamaError.tokenizeFailed(status)
        }
        var segments: [PromptSegment] = []
        for index in 0..<mtmd_input_chunks_size(chunks) {
            guard let chunk = mtmd_input_chunks_get(chunks, index) else { continue }
            if mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT {
                var count = 0
                let pointer = mtmd_input_chunk_get_tokens_text(chunk, &count)
                segments.append(.text(pointer.map { Array(UnsafeBufferPointer(start: $0, count: count)) } ?? []))
            } else {
                let identifier = mtmd_input_chunk_get_id(chunk).map { String(cString: $0) } ?? ""
                segments.append(.media(
                    id: identifier,
                    tokens: Int(mtmd_input_chunk_get_n_tokens(chunk)),
                    positions: Int(mtmd_input_chunk_get_n_pos(chunk))
                ))
            }
        }
        return TokenizedPrompt(handle: chunks, segments: segments)
    }

    private func piece(for token: llama_token) -> [UInt8] {
        var buffer = [CChar](repeating: 0, count: 64)
        var length = llama_token_to_piece(vocab, token, &buffer, Int32(buffer.count), 0, false)
        if length < 0 {
            buffer = [CChar](repeating: 0, count: Int(-length))
            length = llama_token_to_piece(vocab, token, &buffer, Int32(buffer.count), 0, false)
        }
        return buffer.prefix(Int(max(0, length))).map { UInt8(bitPattern: $0) }
    }

    private static func makeSampler(temperature: Double) -> UnsafeMutablePointer<llama_sampler> {
        let sampler = llama_sampler_chain_init(llama_sampler_chain_default_params())!
        if temperature <= 0 {
            llama_sampler_chain_add(sampler, llama_sampler_init_greedy())
        } else {
            llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40))
            llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.95, 1))
            llama_sampler_chain_add(sampler, llama_sampler_init_temp(Float(temperature)))
            llama_sampler_chain_add(sampler, llama_sampler_init_dist(UInt32.random(in: 0...UInt32.max)))
        }
        return sampler
    }
}

/// Token pieces can split a multi-byte UTF-8 character; emit only complete characters.
struct UTF8StreamDecoder {
    private var pending: [UInt8] = []

    mutating func append(_ bytes: [UInt8]) -> String? {
        pending += bytes
        if let text = String(bytes: pending, encoding: .utf8) {
            pending.removeAll()
            return text
        }
        // An incomplete sequence is at most 3 bytes; anything longer is invalid data.
        if pending.count > 8 { return flush() }
        return nil
    }

    mutating func flush() -> String? {
        guard !pending.isEmpty else { return nil }
        defer { pending.removeAll() }
        return String(decoding: pending, as: UTF8.self)
    }
}

extension LlamaRuntime {
    /// Applies the model's selected LoRA adapter, or else the one the launch arguments name for experiments
    /// (`-llamaLoraPath FILE`, relative to the model's folder, and `-llamaLoraScale S`, default 1).
    /// Returns the adapter's file name, or nil when none is applied. The model owns the adapter.
    fileprivate static func applyAdapter(
        configuredPath: String?, to model: OpaquePointer, context: OpaquePointer, modelPath: String
    ) throws -> String? {
        let path: String
        if let configuredPath {
            path = configuredPath
        } else if let name = UserDefaults.standard.string(forKey: "llamaLoraPath") {
            let folder = URL(fileURLWithPath: modelPath).deletingLastPathComponent()
            path = name.hasPrefix("/") ? name : folder.appendingPathComponent(name).path
        } else {
            return nil
        }
        guard let adapter = llama_adapter_lora_init(model, path) else {
            throw LlamaError.adapterLoadFailed(LlamaLogCapture.summary())
        }
        var adapters: [OpaquePointer?] = [adapter]
        var scales: [Float] = [UserDefaults.standard.string(forKey: "llamaLoraScale").flatMap { Float($0) } ?? 1]
        guard llama_set_adapters_lora(context, &adapters, 1, &scales) == 0 else {
            throw LlamaError.adapterLoadFailed(LlamaLogCapture.summary())
        }
        return URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent
    }
}
