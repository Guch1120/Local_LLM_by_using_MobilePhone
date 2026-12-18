#if canImport(CoreML) && arch(arm64)
import CoreGraphics
import CoreML
import Foundation
import ImageIO

/// LiquidAI d1-2B converted to Core ML (`scripts/coreml/convert_d1.py`), so its language model can run on the Neural
/// Engine instead of the GPU. The model is cut into chunks of layers; each chunk is one `.mlpackage` in a folder under
/// Application Support/CoreML. The chunks take a fixed number of positions (`length`): shorter prompts are padded and
/// masked. Only the logits of a fixed set of rows come out (the answer letters and the evenly spaced logits kept as
/// features); the token ids of those rows are in the last chunk's metadata.
enum NeuralEngineModel {
    static let width = 2048
    static let window = 256

    /// Folders under Application Support/CoreML that hold a chunked model.
    static func folders() -> [URL] {
        guard let base = try? root(), let items = try? FileManager.default.contentsOfDirectory(
            at: base, includingPropertiesForKeys: nil
        ) else { return [] }
        return items.filter { !chunkURLs(in: $0).isEmpty }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    static func root() throws -> URL {
        try FileManager.default.url(
            for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true
        )
        .appendingPathComponent("CoreML", isDirectory: true)
    }

    static func chunkURLs(in folder: URL) -> [URL] {
        let items = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        return items.filter { $0.pathExtension == "mlpackage" && !$0.lastPathComponent.hasPrefix("vision") }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    /// The image encoder converted for one picture size (`vision-HEIGHTxWIDTH.mlpackage`), if the folder has one.
    static func visionURL(in folder: URL) -> URL? {
        let items = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        return items.first { $0.pathExtension == "mlpackage" && $0.lastPathComponent.hasPrefix("vision") }
    }

    /// The compiled chunk, compiled on the device the first time and kept next to the package.
    static func compiled(_ package: URL) async throws -> URL {
        let compiled = package.deletingPathExtension().appendingPathExtension("mlmodelc")
        if !FileManager.default.fileExists(atPath: compiled.path) {
            let temporary = try await MLModel.compileModel(at: package)
            try FileManager.default.moveItem(at: temporary, to: compiled)
        }
        return compiled
    }

    static func metadata(_ model: MLModel) -> [String: String] {
        model.modelDescription.metadata[.creatorDefinedKey] as? [String: String] ?? [:]
    }

    /// The inputs of the first chunk, the masks every chunk takes, and the last chunk's position to score.
    /// `sequence` holds a token id per position, or -1 where the next row of `image` (`width` values each, the
    /// projected image embeddings) goes.
    struct Inputs {
        var first: [String: MLFeatureValue]
        var masks: [String: MLFeatureValue]
        var last: MLFeatureValue
    }

    static func inputs(sequence: [Int32], image: [Float], length: Int) throws -> Inputs {
        let count = sequence.count
        guard count > 0, count <= length else { throw CocoaError(.coderInvalidValue) }
        let tokens = try MLMultiArray(shape: [1, NSNumber(value: length)], dataType: .int32)
        let picture = try array([1, width, 1, length])
        let isImage = try array([1, 1, 1, length])
        let last = try array([1, 1, 1, length])
        var row = 0
        tokens.withUnsafeMutableBufferPointer(ofType: Int32.self) { pointer, _ in
            for index in 0..<length { pointer[index] = index < count ? max(sequence[index], 0) : 0 }
        }
        picture.withUnsafeMutableBufferPointer(ofType: Float16.self) { pointer, _ in
            for index in 0..<count where sequence[index] < 0 {
                for channel in 0..<width { pointer[channel * length + index] = Float16(image[row * width + channel]) }
                row += 1
            }
        }
        isImage.withUnsafeMutableBufferPointer(ofType: Float16.self) { pointer, _ in
            for index in 0..<count where sequence[index] < 0 { pointer[index] = 1 }
        }
        last.withUnsafeMutableBufferPointer(ofType: Float16.self) { pointer, _ in pointer[count - 1] = 1 }
        let (full, sliding) = try masks(count, length: length)
        return Inputs(
            first: [
                "tokens": MLFeatureValue(multiArray: tokens), "image": MLFeatureValue(multiArray: picture),
                "isImage": MLFeatureValue(multiArray: isImage)
            ],
            masks: ["maskFull": MLFeatureValue(multiArray: full), "maskSwa": MLFeatureValue(multiArray: sliding)],
            last: MLFeatureValue(multiArray: last)
        )
    }

    /// Runs one chunk. `state` is the first chunk's inputs, or the previous chunk's output; the result is the next
    /// chunk's input, or the logits after the last chunk.
    static func run(
        _ model: MLModel, state: [String: MLFeatureValue], inputs: Inputs, isLast: Bool
    ) throws -> [String: MLFeatureValue] {
        var features = state.merging(inputs.masks) { $1 }
        if isLast { features["last"] = inputs.last }
        let output = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: features))
        let name = isLast ? "logits" : "hiddenOut"
        guard let value = output.featureValue(for: name) else { throw CocoaError(.coderValueNotFound) }
        return [isLast ? "logits" : "hidden": value]
    }

    static func logits(_ state: [String: MLFeatureValue]) -> [Float] {
        guard let logits = state["logits"]?.multiArrayValue else { return [] }
        let stride = logits.strides[1].intValue
        return logits.withUnsafeBufferPointer(ofType: Float16.self) { pointer in
            (0..<logits.shape[1].intValue).map { Float(pointer[$0 * stride]) }
        }
    }

    private static func array(_ shape: [Int]) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        array.withUnsafeMutableBytes { pointer, _ in pointer.initializeMemory(as: UInt8.self, repeating: 0) }
        return array
    }

    /// Additive masks laid out (key, query): full attention reads every real position both ways; sliding window
    /// attention reads only earlier positions inside the window.
    private static func masks(_ count: Int, length: Int) throws -> (MLMultiArray, MLMultiArray) {
        let full = try array([1, length, 1, length]), sliding = try array([1, length, 1, length])
        let blocked = Float16(-1e4)
        full.withUnsafeMutableBufferPointer(ofType: Float16.self) { pointer, _ in
            for key in count..<length { for query in 0..<length { pointer[key * length + query] = blocked } }
        }
        sliding.withUnsafeMutableBufferPointer(ofType: Float16.self) { pointer, _ in
            for key in 0..<length {
                for query in 0..<length where key >= count || key > query || query - key >= window {
                    pointer[key * length + query] = blocked
                }
            }
        }
        return (full, sliding)
    }

    /// Memory the app uses now, in MB (what the per-app limit counts).
    static func footprintMegabytes() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576 : 0
    }

    /// How many operations of a compiled chunk Core ML places on the Neural Engine, the GPU and the CPU.
    static func placement(_ compiled: URL, configuration: MLModelConfiguration) async -> String? {
        guard #available(iOS 17.4, *),
              let plan = try? await MLComputePlan.load(contentsOf: compiled, configuration: configuration),
              case let .program(program) = plan.modelStructure,
              let main = program.functions["main"] else { return nil }
        var counts = (engine: 0, gpu: 0, cpu: 0)
        for operation in main.block.operations where operation.operatorName != "const" {
            switch plan.deviceUsage(for: operation)?.preferred {
            case .neuralEngine: counts.engine += 1
            case .gpu: counts.gpu += 1
            case .cpu: counts.cpu += 1
            default: break
            }
        }
        return "NE \(counts.engine) / GPU \(counts.gpu) / CPU \(counts.cpu)"
    }
}

/// A converted model kept loaded for play: the language model of a decision runs on it instead of llama.cpp, from the
/// token ids and image embeddings llama.cpp prepares.
final class NeuralEngineLanguageModel: @unchecked Sendable {
    static let shared = NeuralEngineLanguageModel()

    private struct Loaded {
        var name: String
        var chunks: [MLModel]
        var length: Int
        var rows: [Int32: Int]
        var featureRows: Range<Int>
        var vision: Vision?
    }

    private struct Vision {
        var model: MLModel
        var height: Int
        var width: Int
        var tokens: Int
    }

    private let lock = NSLock()
    private var loaded: Loaded?
    private var lastImage: EncodedImage?

    private struct EncodedImage {
        var name: String
        var jpeg: Data
        var rows: [Float]
        var tokens: Int
    }

    var loadedName: String? { lock.withLock { loaded?.name } }

    /// Loads the model in Application Support/CoreML/`name` on the Neural Engine, unless it is the one loaded.
    func prepare(_ name: String) async throws {
        if loadedName == name { return }
        unload()
        let folder = try NeuralEngineModel.root().appendingPathComponent(name, isDirectory: true)
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        var chunks: [MLModel] = []
        for package in NeuralEngineModel.chunkURLs(in: folder) {
            let compiled = try await NeuralEngineModel.compiled(package)
            chunks.append(try MLModel(contentsOf: compiled, configuration: configuration))
        }
        guard let first = chunks.first, let last = chunks.last,
              let length = Int(NeuralEngineModel.metadata(first)["length"] ?? "") else {
            throw CocoaError(.fileNoSuchFile)
        }
        let ids = (NeuralEngineModel.metadata(last)["rows"] ?? "").split(separator: ",").compactMap { Int32($0) }
        let featureCount = 1024
        guard ids.count >= featureCount else { throw CocoaError(.fileReadCorruptFile) }
        var rows: [Int32: Int] = [:]
        for (index, id) in ids.enumerated().reversed() { rows[id] = index }
        var vision: Vision?
        if let package = NeuralEngineModel.visionURL(in: folder) {
            let compiled = try await NeuralEngineModel.compiled(package)
            let model = try MLModel(contentsOf: compiled, configuration: configuration)
            let metadata = NeuralEngineModel.metadata(model)
            if let height = Int(metadata["height"] ?? ""), let width = Int(metadata["width"] ?? ""),
               let tokens = Int(metadata["tokens"] ?? "") {
                vision = Vision(model: model, height: height, width: width, tokens: tokens)
            }
        }
        lock.withLock {
            loaded = Loaded(
                name: name, chunks: chunks, length: length, rows: rows,
                featureRows: (ids.count - featureCount)..<ids.count, vision: vision
            )
        }
    }

    /// The image embeddings (`tokens` rows of `width` values) of a JPEG screen from the converted image encoder,
    /// stretched to its size; nil when the loaded model has no image encoder.
    func imageEmbeddings(name: String, jpeg: Data) throws -> (rows: [Float], tokens: Int)? {
        // The observations ask about the same screen as the decision; it is encoded once.
        if let last = lock.withLock({ lastImage }), last.name == name, last.jpeg == jpeg { return (last.rows, last.tokens) }
        guard let model = lock.withLock({ loaded }), model.name == name, let vision = model.vision,
              let source = CGImageSourceCreateWithData(jpeg as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return nil }
        let (height, width) = (vision.height, vision.width)
        var rgba = [UInt8](repeating: 0, count: height * width * 4)
        let drawn: Bool = rgba.withUnsafeMutableBytes { buffer in
            guard let context = CGContext(
                data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            ) else { return false }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { return nil }
        let shape = [1, 3, height, width].map { NSNumber(value: $0) }
        let pixels = try MLMultiArray(shape: shape, dataType: .float16)
        pixels.withUnsafeMutableBufferPointer(ofType: Float16.self) { pointer, _ in
            let plane = height * width
            for index in 0..<plane {
                for channel in 0..<3 {
                    pointer[channel * plane + index] = Float16(Float(rgba[index * 4 + channel]) / 127.5 - 1)
                }
            }
        }
        let output = try vision.model.prediction(from: MLDictionaryFeatureProvider(
            dictionary: ["pixels": MLFeatureValue(multiArray: pixels)]
        ))
        guard let embeddings = output.featureValue(for: "embeddings")?.multiArrayValue else { return nil }
        let (tokens, size) = (vision.tokens, NeuralEngineModel.width)
        var rows = [Float](repeating: 0, count: tokens * size)
        // Core ML may pad the rows of an output, so the strides say where each value is.
        let strides = embeddings.strides.map(\.intValue)
        embeddings.withUnsafeBufferPointer(ofType: Float16.self) { pointer in
            for channel in 0..<size {
                for token in 0..<tokens {
                    rows[token * size + channel] = Float(pointer[channel * strides[1] + token * strides[3]])
                }
            }
        }
        lock.withLock { lastImage = EncodedImage(name: name, jpeg: jpeg, rows: rows, tokens: tokens) }
        return (rows, tokens)
    }

    func unload() {
        lock.withLock { (loaded, lastImage) = (nil, nil) }
    }

    /// The logit of each requested token, and the evenly spaced logits kept as features; nil when `name` is not
    /// loaded or the prompt is longer than the model's positions.
    func logits(
        name: String, sequence: [Int32], image: [Float], tokens: [Int32]
    ) throws -> (values: [Float?], features: [Float])? {
        guard let model = lock.withLock({ loaded }), model.name == name, sequence.count <= model.length else {
            return nil
        }
        let inputs = try NeuralEngineModel.inputs(sequence: sequence, image: image, length: model.length)
        var state = inputs.first
        for (index, chunk) in model.chunks.enumerated() {
            let isLast = index == model.chunks.count - 1
            state = try NeuralEngineModel.run(chunk, state: state, inputs: inputs, isLast: isLast)
        }
        let logits = NeuralEngineModel.logits(state)
        guard logits.count >= model.featureRows.upperBound else { return nil }
        return (tokens.map { model.rows[$0].map { logits[$0] } }, Array(logits[model.featureRows]))
    }
}

/// Speed, memory and agreement of a converted model on one kind of processor, measured on real inputs that come with
/// llama.cpp's logits for them (`verify/seqN_tok.bin`, `verify/seqN_emb.bin`, `verify/ref.bin`). The chunks are loaded
/// one at a time and released before the next, so a model too large to hold whole can still be measured; the time of
/// one decision is the sum of the chunks' times.
struct NeuralEngineReport: Codable, Identifiable, Sendable {
    var id: String { units }
    var units: String
    var loadSeconds: Double = 0
    var totalMilliseconds: Double = 0
    var chunkMilliseconds: [Double] = []
    var chunkMegabytes: [Double] = []
    var placements: [String] = []
    var maxDifference: Double?
    var sameAnswers: Int?
    var checked: Int?
    var thermalState: String
    var error: String?

    static let choices: [(String, MLComputeUnits)] = [
        ("Neural Engine", .cpuAndNeuralEngine), ("GPU", .cpuAndGPU), ("すべて", .all)
    ]

    static func measure(folder: URL, units: (String, MLComputeUnits), runs: Int = 10) async -> NeuralEngineReport {
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        var report = NeuralEngineReport(units: units.0, thermalState: "\(thermal)")
        do {
            let packages = NeuralEngineModel.chunkURLs(in: folder)
            let configuration = MLModelConfiguration()
            configuration.computeUnits = units.1
            let examples = examples(folder.appendingPathComponent("verify"))
            guard !examples.isEmpty else { throw CocoaError(.fileNoSuchFile) }
            var length = 0
            var inputs: [NeuralEngineModel.Inputs] = []
            var states: [[String: MLFeatureValue]] = []
            for (index, package) in packages.enumerated() {
                let before = NeuralEngineModel.footprintMegabytes()
                let start = Date()
                let compiled = try await NeuralEngineModel.compiled(package)
                let model = try MLModel(contentsOf: compiled, configuration: configuration)
                report.loadSeconds += Date().timeIntervalSince(start)
                if index == 0 {
                    length = Int(NeuralEngineModel.metadata(model)["length"] ?? "") ?? 0
                    inputs = try examples.map {
                        try NeuralEngineModel.inputs(sequence: $0.sequence, image: $0.image, length: length)
                    }
                    states = inputs.map(\.first)
                }
                let placement = await NeuralEngineModel.placement(compiled, configuration: configuration)
                report.placements.append(placement ?? "?")
                let isLast = index == packages.count - 1
                var times: [Double] = []
                for run in 0..<(runs + 2) {
                    let begin = Date()
                    _ = try NeuralEngineModel.run(model, state: states[0], inputs: inputs[0], isLast: isLast)
                    if run >= 2 { times.append(Date().timeIntervalSince(begin) * 1000) }
                }
                report.chunkMegabytes.append(NeuralEngineModel.footprintMegabytes() - before)
                report.chunkMilliseconds.append(times.sorted()[times.count / 2])
                states = try zip(states, inputs).map {
                    try NeuralEngineModel.run(model, state: $0, inputs: $1, isLast: isLast)
                }
            }
            report.totalMilliseconds = report.chunkMilliseconds.reduce(0, +)
            report.compare(states.map(NeuralEngineModel.logits), with: examples.map(\.reference))
        } catch {
            report.error = error.localizedDescription
        }
        report.thermalState += "→\(ProcessInfo.processInfo.thermalState.rawValue)"
        return report
    }

    /// The largest difference from llama.cpp's logits, and how often the best of the first three letters is the same.
    private mutating func compare(_ results: [[Float]], with references: [[Float]]) {
        var difference = 0.0, same = 0
        let pick = { (values: [Float]) in values.prefix(3).enumerated().max { $0.element < $1.element }?.offset }
        for (logits, reference) in zip(results, references) {
            difference = max(difference, zip(logits, reference).map { Double(abs($0 - $1)) }.max() ?? 0)
            same += pick(logits) == pick(reference) ? 1 : 0
        }
        (maxDifference, sameAnswers, checked) = (difference, same, references.count)
    }

    private struct Example {
        var sequence: [Int32]
        var image: [Float]
        var reference: [Float]
    }

    private static func examples(_ folder: URL) -> [Example] {
        let file = { (name: String) in try? Data(contentsOf: folder.appendingPathComponent(name)) }
        var sequences: [(tokens: Data, image: Data)] = []
        while let tokens = file("seq\(sequences.count)_tok.bin"), let image = file("seq\(sequences.count)_emb.bin") {
            sequences.append((tokens, image))
        }
        guard let references = file("ref.bin"), !sequences.isEmpty else { return [] }
        let reference: [Float] = values(references)
        let rows = reference.count / sequences.count
        return sequences.enumerated().map { index, item in
            Example(
                sequence: values(item.tokens), image: values(item.image),
                reference: Array(reference[(index * rows)..<((index + 1) * rows)])
            )
        }
    }

    private static func values<T>(_ data: Data) -> [T] {
        data.withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
    }
}
#endif
