#if canImport(CoreML) && arch(arm64)
import CoreML
import Foundation

/// LiquidAI d1-2B converted to Core ML (`scripts/coreml/convert_d1.py`), so its language model can run on the Neural
/// Engine instead of the GPU. The model is cut into chunks of layers; each chunk is one `.mlpackage` in a folder under
/// Application Support/CoreML. The chunks take a fixed number of positions (`length`): shorter prompts are padded and
/// masked. Only the logits of `rows` come out (the answer letters and the evenly spaced logits kept as features).
final class NeuralEngineModel: @unchecked Sendable {
    static let width = 2048
    static let window = 256

    let length: Int
    let rows: [Int32]
    private let chunks: [MLModel]

    private init(length: Int, rows: [Int32], chunks: [MLModel]) {
        self.length = length
        self.rows = rows
        self.chunks = chunks
    }

    /// Folders under Application Support/CoreML that hold a chunked model.
    static func folders() -> [URL] {
        guard let base = try? root(), let items = try? FileManager.default.contentsOfDirectory(
            at: base, includingPropertiesForKeys: nil
        ) else { return [] }
        return items.filter { chunkURLs(in: $0).count > 0 }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    static func root() throws -> URL {
        try FileManager.default.url(
            for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true
        )
            .appendingPathComponent("CoreML", isDirectory: true)
    }

    static func chunkURLs(in folder: URL) -> [URL] {
        let items = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        return items.filter { $0.pathExtension == "mlpackage" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    /// Compiles each chunk once (the compiled `.mlmodelc` is kept next to the package) and loads them all.
    static func load(folder: URL, units: MLComputeUnits) async throws -> NeuralEngineModel {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units
        var chunks: [MLModel] = []
        for package in chunkURLs(in: folder) {
            let compiled = package.deletingPathExtension().appendingPathExtension("mlmodelc")
            if !FileManager.default.fileExists(atPath: compiled.path) {
                let temporary = try await MLModel.compileModel(at: package)
                try FileManager.default.moveItem(at: temporary, to: compiled)
            }
            chunks.append(try MLModel(contentsOf: compiled, configuration: configuration))
        }
        guard let last = chunks.last, let first = chunks.first else { throw CocoaError(.fileNoSuchFile) }
        let metadata = { (model: MLModel) in
            model.modelDescription.metadata[.creatorDefinedKey] as? [String: String] ?? [:]
        }
        let rows = (metadata(last)["rows"] ?? "").split(separator: ",").compactMap { Int32($0) }
        guard let length = Int(metadata(first)["length"] ?? ""), !rows.isEmpty else {
            throw CocoaError(.fileReadCorruptFile)
        }
        return NeuralEngineModel(length: length, rows: rows, chunks: chunks)
    }

    /// The logits of `rows` at the last position. `sequence` holds a token id per position, or -1 where the next row
    /// of `image` (`width` values each, the projected image embeddings) goes.
    func logits(sequence: [Int32], image: [Float], chunkMilliseconds: inout [Double]) throws -> [Float] {
        let count = sequence.count
        guard count > 0, count <= length else { throw CocoaError(.coderInvalidValue) }
        let width = Self.width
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
        let (full, sliding) = try masks(count)
        var features: [String: MLFeatureValue] = [
            "tokens": MLFeatureValue(multiArray: tokens), "image": MLFeatureValue(multiArray: picture),
            "isImage": MLFeatureValue(multiArray: isImage)
        ]
        chunkMilliseconds = []
        for (index, chunk) in chunks.enumerated() {
            features["maskFull"] = MLFeatureValue(multiArray: full)
            features["maskSwa"] = MLFeatureValue(multiArray: sliding)
            if index == chunks.count - 1 { features["last"] = MLFeatureValue(multiArray: last) }
            let start = Date()
            let output = try chunk.prediction(from: MLDictionaryFeatureProvider(dictionary: features))
            chunkMilliseconds.append(Date().timeIntervalSince(start) * 1000)
            if index == chunks.count - 1 {
                guard let logits = output.featureValue(for: "logits")?.multiArrayValue else { break }
                return (0..<logits.count).map { logits[$0].floatValue }
            }
            guard let hidden = output.featureValue(for: "hiddenOut") else { throw CocoaError(.coderValueNotFound) }
            features = ["hidden": hidden]
        }
        throw CocoaError(.coderValueNotFound)
    }

    private func array(_ shape: [Int]) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        array.withUnsafeMutableBytes { pointer, _ in pointer.initializeMemory(as: UInt8.self, repeating: 0) }
        return array
    }

    /// Additive masks laid out (key, query): full attention reads every real position both ways; sliding window
    /// attention reads only earlier positions inside the window.
    private func masks(_ count: Int) throws -> (MLMultiArray, MLMultiArray) {
        let full = try array([1, length, 1, length]), sliding = try array([1, length, 1, length])
        let blocked = Float16(-1e4)
        full.withUnsafeMutableBufferPointer(ofType: Float16.self) { pointer, _ in
            for key in count..<length { for query in 0..<length { pointer[key * length + query] = blocked } }
        }
        sliding.withUnsafeMutableBufferPointer(ofType: Float16.self) { pointer, _ in
            for key in 0..<length {
                for query in 0..<length where key >= count || key > query || query - key >= Self.window {
                    pointer[key * length + query] = blocked
                }
            }
        }
        return (full, sliding)
    }
}

/// Speed and agreement of a converted model on each kind of processor, measured on real inputs that come with
/// llama.cpp's logits for them (`verify/seqN_tok.bin`, `verify/seqN_emb.bin`, `verify/ref.bin`).
struct NeuralEngineReport: Codable, Identifiable, Sendable {
    var id: String { units }
    var units: String
    var loadSeconds: Double
    var medianMilliseconds: Double
    var minimumMilliseconds: Double
    var chunkMilliseconds: [Double]
    var maxDifference: Double?
    var sameAnswers: Int?
    var checked: Int?
    var thermalState: String
    var error: String?

    static let choices: [(String, MLComputeUnits)] = [
        ("Neural Engine", .cpuAndNeuralEngine), ("GPU", .cpuAndGPU), ("すべて", .all)
    ]

    static func measure(folder: URL, units: (String, MLComputeUnits), runs: Int = 20) async -> NeuralEngineReport {
        var report = NeuralEngineReport(
            units: units.0, loadSeconds: 0, medianMilliseconds: 0, minimumMilliseconds: 0, chunkMilliseconds: [],
            thermalState: "\(ProcessInfo.processInfo.thermalState.rawValue)"
        )
        do {
            let start = Date()
            let model = try await NeuralEngineModel.load(folder: folder, units: units.1)
            report.loadSeconds = Date().timeIntervalSince(start)
            let inputs = examples(folder.appendingPathComponent("verify"), rows: model.rows.count)
            guard let first = inputs.first else { throw CocoaError(.fileNoSuchFile) }
            var parts: [Double] = []
            var times: [Double] = []
            var chunkTimes: [[Double]] = []
            for run in 0..<(runs + 3) {
                let begin = Date()
                _ = try model.logits(sequence: first.sequence, image: first.image, chunkMilliseconds: &parts)
                if run >= 3 {
                    times.append(Date().timeIntervalSince(begin) * 1000)
                    chunkTimes.append(parts)
                }
            }
            times.sort()
            report.medianMilliseconds = times[times.count / 2]
            report.minimumMilliseconds = times[0]
            report.chunkMilliseconds = (0..<(chunkTimes.first?.count ?? 0)).map { index in
                chunkTimes.map { $0[index] }.sorted()[chunkTimes.count / 2]
            }
            var difference = 0.0, same = 0
            for input in inputs {
                let logits = try model.logits(sequence: input.sequence, image: input.image, chunkMilliseconds: &parts)
                difference = max(difference, zip(logits, input.reference).map { Double(abs($0 - $1)) }.max() ?? 0)
                let pick = { (values: [Float]) in
                    values.prefix(3).enumerated().max { $0.element < $1.element }?.offset
                }
                same += pick(logits) == pick(input.reference) ? 1 : 0
            }
            (report.maxDifference, report.sameAnswers, report.checked) = (difference, same, inputs.count)
        } catch {
            report.error = error.localizedDescription
        }
        report.thermalState += "→\(ProcessInfo.processInfo.thermalState.rawValue)"
        return report
    }

    private struct Example {
        var sequence: [Int32]
        var image: [Float]
        var reference: [Float]
    }

    private static func examples(_ folder: URL, rows: Int) -> [Example] {
        guard let references = try? Data(contentsOf: folder.appendingPathComponent("ref.bin")) else { return [] }
        let reference: [Float] = values(references)
        return (0..<(reference.count / rows)).compactMap { index in
            let file = { (suffix: String) in
                try? Data(contentsOf: folder.appendingPathComponent("seq\(index)_\(suffix).bin"))
            }
            guard let tokens = file("tok"), let image = file("emb") else { return nil }
            return Example(
                sequence: values(tokens), image: values(image),
                reference: Array(reference[(index * rows)..<((index + 1) * rows)])
            )
        }
    }

    private static func values<T>(_ data: Data) -> [T] {
        data.withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
    }
}
#endif
