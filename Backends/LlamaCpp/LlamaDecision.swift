import Foundation
import ImageIO
import llama

/// Typed decisions: one forward pass over the state, the images and the question, then the scores of the answer
/// labels at the last position. Nothing is generated.
extension LlamaRuntime {
    var isDecisionModel: Bool { decisionType != nil }

    /// The size of `DecisionResult.features`. The next-token scores are a linear image of the model's last hidden state, so
    /// a fixed, evenly spaced part of them describes what the model saw, for every model and without an embedding mode.
    static let featureCount = 1024

    func decide(_ request: DecisionRequest) throws -> DecisionResult {
        let template = Self.metadata(model, "tokenizer.chat_template.systemone", capacity: 65_536)
        let name = Self.metadata(model, "general.name") ?? Self.metadata(model, "general.basename")
        let format = DecisionFormat.detect(decisionType: decisionType, template: template, name: name)
        let architecture = Self.metadata(model, "general.architecture") ?? ""
        if format == .chat, let decisionType, Self.metadata(model, "\(architecture).decision.block_count") != nil {
            // d1-omni, clef, laya and similar models score options with a head of their own, not with next-token scores.
            throw InferenceError.backendUnavailable(
                "Decision models with a separate decision head ('\(decisionType)') are not supported yet. "
                    + "Use an lfm3-d1 (LiquidAI d1) or openjev model, or any chat model that reads images."
            )
        }
        let media = request.images.map(\.data)
        // The evaluation below replaces whatever conversation the KV cache held.
        promptCache.reset()
        defer { promptCache.reset() }

        if let result = try decideOnNeuralEngine(request, format: format, media: media) { return result }

        var result: DecisionResult
        if format == .chat {
            let formatted = formatPrompt(DecisionPrompt.chatMessages(request), enableThinking: false)
            result = readsWholePrompt
                ? try readInOneBatch(prompt: formatted.prompt, media: formatted.media, addSpecial: true)
                : try readThroughCache(prompt: formatted.prompt, media: formatted.media, addSpecial: true)
        } else {
            let prompt = DecisionPrompt.render(
                request.question, state: request.state, images: media.count, format: format, mediaMarker: mediaMarker
            )
            result = readsWholePrompt
                ? try readInOneBatch(prompt: prompt, media: media, addSpecial: false)
                : try readThroughCache(prompt: prompt, media: media, addSpecial: false)
        }

        guard let pointer = llama_get_logits_ith(context, -1) else { throw LlamaError.decodeFailed(-1) }
        let logits = UnsafeBufferPointer(start: pointer, count: Int(llama_vocab_n_tokens(vocab)))
        let temperature = decisionTemperature(request.question.kind)
        let scores = try DecisionPrompt.labels(for: request.question, format: format).map { texts -> Double in
            let candidates = texts.compactMap(singleToken).map { Double(logits[Int($0)]) }
            guard let best = candidates.max() else { throw LlamaError.tokenizeFailed(-1) }
            return best / temperature
        }
        let features = request.wantsFeatures
            ? (0..<Self.featureCount).map { logits[$0 * logits.count / Self.featureCount] } : []
        result = DecisionResult(
            scores: scores, features: features, promptTokens: result.promptTokens,
            encodeMilliseconds: result.encodeMilliseconds, decodeMilliseconds: result.decodeMilliseconds
        )
        return result
    }

    /// For causal models: the same path as a chat prompt.
    private func readThroughCache(prompt: String, media: [Data], addSpecial: Bool) throws -> DecisionResult {
        let start = Date()
        let evaluation = try evaluate(prompt: prompt, media: media, addSpecial: addSpecial)
        return DecisionResult(
            scores: [], promptTokens: evaluation.promptTokens, decodeMilliseconds: Date().timeIntervalSince(start) * 1000
        )
    }

    /// For models that attend in both directions: text tokens and image embeddings go into a single batch.
    private func readInOneBatch(prompt: String, media: [Data], addSpecial: Bool) throws -> DecisionResult {
        let chunks = try tokenize(prompt: prompt, media: media, addSpecial: addSpecial)
        defer { if let handle = chunks.handle { mtmd_input_chunks_free(handle) } }
        let needed = chunks.segments.reduce(0) { $0 + $1.tokenCount }
        guard needed < Int(batchSize) else { throw LlamaError.promptTooLong(needed, Int(batchSize)) }
        guard let batch = llama_batch_ext_init(context) else { throw LlamaError.decodeFailed(-1) }
        defer { llama_batch_ext_free(batch) }

        var position: llama_pos = 0
        var last: Int32 = -1
        var encodeTime = 0.0
        for (index, segment) in chunks.segments.enumerated() {
            switch segment {
            case let .text(tokens):
                for token in tokens {
                    last = llama_batch_ext_add_token(batch, 0, token)
                    guard last >= 0 else { throw LlamaError.decodeFailed(last) }
                    let positions = [llama_pos](repeating: position, count: 4)
                    _ = llama_batch_ext_set_pos(batch, last, positions)
                    position += 1
                }
            case let .media(_, tokens, positions):
                guard let multimodal, let chunk = chunks.chunk(at: index) else { throw LlamaError.decodeFailed(-1) }
                let start = Date()
                let status = mtmd_encode_chunk(multimodal, chunk)
                guard status == 0, let embeddings = mtmd_get_output_embd(multimodal) else { throw LlamaError.decodeFailed(status) }
                encodeTime += Date().timeIntervalSince(start)
                last = try addImage(chunk, embeddings: embeddings, count: tokens, at: position, to: batch)
                position += llama_pos(positions)
            }
        }
        guard last >= 0 else { throw LlamaError.tokenizeFailed(0) }
        _ = llama_batch_ext_set_output_logits(batch, last, true)
        if let memory = llama_get_memory(context) { llama_memory_clear(memory, true) }
        let start = Date()
        let status = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch)
        guard status == 0 else { throw LlamaError.decodeFailed(status) }
        llama_synchronize(context)
        return DecisionResult(
            scores: [], promptTokens: needed, encodeMilliseconds: encodeTime * 1000,
            decodeMilliseconds: Date().timeIntervalSince(start) * 1000
        )
    }

    /// The same decision with the language model on the Neural Engine (Core ML). llama.cpp tokenizes the prompt; the
    /// image goes through the converted image encoder when the model folder has one, otherwise through llama.cpp. nil
    /// when the request does not ask for it, that model is not loaded, or the prompt does not fit it (LiquidAI d1 only).
    private func decideOnNeuralEngine(
        _ request: DecisionRequest, format: DecisionFormat, media: [Data]
    ) throws -> DecisionResult? {
        #if arch(arm64)
        guard let name = request.neuralEngineModel, readsWholePrompt, format != .chat else { return nil }
        let prompt = DecisionPrompt.render(
            request.question, state: request.state, images: media.count, format: format, mediaMarker: mediaMarker
        )
        let encodeStart = Date()
        var sequence: [Int32], image: [Float]
        let engine = NeuralEngineLanguageModel.shared
        if media.count == 1, let encoded = try engine.imageEmbeddings(name: name, jpeg: media[0]),
           let tokens = try neuralEngineSequence(prompt: prompt, media: media),
           tokens.filter({ $0 < 0 }).count == encoded.tokens {
            (sequence, image) = (tokens, encoded.rows)
        } else {
            (sequence, image) = try neuralEngineInputs(prompt: prompt, media: media)
        }
        let encode = Date().timeIntervalSince(encodeStart) * 1000
        let labels = DecisionPrompt.labels(for: request.question, format: format).map { $0.compactMap(singleToken) }
        let start = Date()
        guard let output = try NeuralEngineLanguageModel.shared.logits(
            name: name, sequence: sequence, image: image, tokens: labels.flatMap { $0 }.map { Int32($0) }
        ) else { return nil }
        let decode = Date().timeIntervalSince(start) * 1000
        let temperature = decisionTemperature(request.question.kind)
        var offset = 0
        var scores: [Double] = []
        for group in labels {
            let values = output.values[offset..<(offset + group.count)].compactMap { $0 }
            offset += group.count
            guard let best = values.max() else { return nil }
            scores.append(Double(best) / temperature)
        }
        return DecisionResult(
            scores: scores, features: request.wantsFeatures ? output.features : [], promptTokens: sequence.count,
            encodeMilliseconds: encode, decodeMilliseconds: decode
        )
        #else
        return nil
        #endif
    }

    /// The token ids of a prompt with its picture (-1 at the image rows), without encoding the picture. They depend
    /// only on the prompt and the picture's size, so they are kept for the next screen of the same size.
    private func neuralEngineSequence(prompt: String, media: [Data]) throws -> [Int32]? {
        guard let source = CGImageSourceCreateWithData(media[0] as CFData, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = properties[kCGImagePropertyPixelWidth] as? Int,
              let height = properties[kCGImagePropertyPixelHeight] as? Int else { return nil }
        let key = "\(width)x\(height)\n\(prompt)"
        if let known = neuralEngineSequences[key] { return known }
        let chunks = try tokenize(prompt: prompt, media: media, addSpecial: false)
        defer { if let handle = chunks.handle { mtmd_input_chunks_free(handle) } }
        var sequence: [Int32] = []
        for segment in chunks.segments {
            switch segment {
            case let .text(tokens): sequence += tokens
            case let .media(_, tokens, _): sequence += [Int32](repeating: -1, count: tokens)
            }
        }
        if neuralEngineSequences.count >= 16 { neuralEngineSequences.removeAll() }
        neuralEngineSequences[key] = sequence
        return sequence
    }

    /// A token id per position (-1 for image rows) and the image rows, as the Core ML chunks take them.
    private func neuralEngineInputs(prompt: String, media: [Data]) throws -> ([Int32], [Float]) {
        let chunks = try tokenize(prompt: prompt, media: media, addSpecial: false)
        defer { if let handle = chunks.handle { mtmd_input_chunks_free(handle) } }
        let width = Int(llama_model_n_embd_inp(model))
        var sequence: [Int32] = []
        var image: [Float] = []
        for (index, segment) in chunks.segments.enumerated() {
            switch segment {
            case let .text(tokens):
                sequence += tokens
            case let .media(_, tokens, _):
                guard let multimodal, let chunk = chunks.chunk(at: index) else { throw LlamaError.decodeFailed(-1) }
                let status = mtmd_encode_chunk(multimodal, chunk)
                guard status == 0, let embeddings = mtmd_get_output_embd(multimodal) else {
                    throw LlamaError.decodeFailed(status)
                }
                image += UnsafeBufferPointer(start: embeddings, count: tokens * width)
                sequence += [Int32](repeating: -1, count: tokens)
            }
        }
        return (sequence, image)
    }

    /// Returns the batch index of the last added row.
    private func addImage(
        _ chunk: OpaquePointer, embeddings: UnsafeMutablePointer<Float>, count: Int, at start: llama_pos, to batch: OpaquePointer
    ) throws -> Int32 {
        let width = Int(llama_model_n_embd_inp(model))
        let grid = multimodal.flatMap { mtmd_decode_use_mrope($0) ? mtmd_input_chunk_get_tokens_image(chunk) : nil }
        var last: Int32 = -1
        for row in 0..<count {
            let embedding = llama_embd(data: UnsafePointer(embeddings + row * width), n_rows: 1, n_embd: width)
            last = llama_batch_ext_add_embd(batch, 0, embedding)
            guard last >= 0 else { throw LlamaError.decodeFailed(last) }
            var positions = [llama_pos](repeating: start + llama_pos(row), count: 4)
            if let grid {
                let place = mtmd_image_tokens_get_decoder_pos(grid, start, row)
                positions = [llama_pos(place.t), llama_pos(place.y), llama_pos(place.x), llama_pos(place.z)]
            }
            _ = llama_batch_ext_set_pos(batch, last, positions)
        }
        return last
    }

    private func singleToken(_ text: String) -> llama_token? {
        var tokens = [llama_token](repeating: 0, count: 8)
        let count = llama_tokenize(vocab, text, Int32(text.utf8.count), &tokens, Int32(tokens.count), false, false)
        return count == 1 ? tokens[0] : nil
    }

    /// The calibration temperature stored with the model; 1 when it has none.
    private func decisionTemperature(_ kind: DecisionQuestion.Kind) -> Double {
        let architecture = Self.metadata(model, "general.architecture") ?? ""
        let value = Self.metadata(model, "\(architecture).decision.temperature.\(kind.rawValue)").flatMap(Double.init)
        return value.flatMap { $0 > 0 ? $0 : nil } ?? 1
    }
}
