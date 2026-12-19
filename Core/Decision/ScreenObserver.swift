import Foundation
#if canImport(Accelerate)
import Accelerate
#endif

/// One screen for the observer: its pixels (RGB planes, 0...255) and, for each observation, whether the decision model
/// answered yes.
struct ObserverSample: Sendable {
    let pixels: [UInt8]
    let answers: [Bool]
    /// Which answers are known (nil: all). An unknown one adds nothing to the loss: for the risk of each move, only the
    /// move that was made has an outcome.
    var known: [Bool]?
}

struct ObserverTrainingReport: Codable, Sendable, Equatable {
    let samples: Int
    let validationSamples: Int
    /// Share of the held-out answers (all observations together) that the observer gives as the model did.
    let agreement: Double?
    /// Mean loss on the training examples after each pass, and on the held-out ones (the first member's).
    var trainingLoss: [Double] = []
    var validationLoss: [Double] = []
}

/// A small convolutional network that answers a game's yes-or-no observations from a downscaled screen, trained on the
/// phone from the decision model's own answers. It answers in about a millisecond, where the model takes a pass for
/// each question: its answers become sentences of the situation, so that the model's single pass reads them.
///
/// Layers: per conv layer a 3 x 3 convolution (padding 1), ReLU and 2 x 2 max pooling; then a hidden layer and one output
/// per observation. Several members trained from different seeds are averaged, since one alone varies from seed to seed.
struct ScreenObserver: Codable, Sendable, Equatable {
    static let defaultHeight = 80
    static let defaultWidth = 64

    /// The observations' questions, in output order.
    let questions: [String]
    let height: Int
    let width: Int
    let channels: [Int]
    let hiddenSize: Int
    /// Per colour plane: (value / 255 - mean) * scale.
    private(set) var mean: [Float] = [0, 0, 0]
    private(set) var scale: [Float] = [1, 1, 1]
    private(set) var members: [[Float]] = []
    private(set) var report: ObserverTrainingReport?

    init(questions: [String], height: Int = defaultHeight, width: Int = defaultWidth, channels: [Int] = [16, 32, 32, 32],
         hiddenSize: Int = 64) {
        self.questions = questions
        self.height = height
        self.width = width
        self.channels = channels
        self.hiddenSize = hiddenSize
    }

    var inputCount: Int { 3 * height * width }
    var shape: ObserverShape { ObserverShape(height: height, width: width, channels: channels, hidden: hiddenSize, outputs: questions.count) }

    /// For each observation, the log-odds of yes (above 0 means yes), averaged over the members as probabilities.
    func answers(_ pixels: [UInt8]) -> [Float] {
        guard pixels.count == inputCount, !members.isEmpty else { return [] }
        let input = normalized([pixels])
        var probability = [Float](repeating: 0, count: questions.count)
        for parameters in members {
            var pass = ObserverPass(shape: shape, batch: 1)
            let logits = pass.forward(input, parameters: parameters)
            for index in probability.indices { probability[index] += 1 / (1 + expf(-logits[index])) }
        }
        return probability.map { value in
            let mean = min(max(value / Float(members.count), 1e-6), 1 - 1e-6)
            return logf(mean / (1 - mean))
        }
    }

    /// Input planes for a batch, laid out [channel][sample][row][column].
    fileprivate func normalized(_ batch: [[UInt8]]) -> [Float] {
        let plane = height * width
        var input = [Float](repeating: 0, count: 3 * batch.count * plane)
        for (sample, pixels) in batch.enumerated() {
            for channel in 0..<3 {
                let target = (channel * batch.count + sample) * plane
                let source = channel * plane
                let mean = mean[channel], scale = scale[channel]
                for index in 0..<plane { input[target + index] = (Float(pixels[source + index]) / 255 - mean) * scale }
            }
        }
        return input
    }

    // MARK: Training

    /// Trains `memberCount` members from scratch, or goes on training the members of `previous` (same questions and
    /// layers) with its normalization. The newest tenth of the samples is held out to choose each member's pass and to
    /// report agreement. A yes counts `positiveWeight` times in the loss. `progress` gets 0...1 and returns false to stop.
    static func train(
        samples: [ObserverSample], questions: [String], height: Int = defaultHeight, width: Int = defaultWidth,
        channels: [Int] = [16, 32, 32, 32], hiddenSize: Int = 64, memberCount: Int = 3, epochs: Int = 12,
        positiveWeight: Float = 1, previous: ScreenObserver? = nil, seed: UInt64 = 1,
        progress: (Double) -> Bool = { _ in true }
    ) -> ScreenObserver? {
        var observer = ScreenObserver(questions: questions, height: height, width: width, channels: channels, hiddenSize: hiddenSize)
        let usable = samples.filter {
            $0.pixels.count == observer.inputCount && $0.answers.count == questions.count && ($0.known?.count ?? questions.count) == questions.count
        }
        guard usable.count >= 10, !questions.isEmpty else { return nil }
        let held = usable.count >= 50 ? usable.count / 10 : 0
        let training = Array(usable.dropLast(held)), validation = Array(usable.suffix(held))
        let start = previous.flatMap { $0.questions == questions && $0.shape.parameterCount == observer.shape.parameterCount ? $0 : nil }
        if let start {
            (observer.mean, observer.scale) = (start.mean, start.scale)
        } else {
            observer.fitNormalization(training)
        }
        let count = start?.members.count ?? memberCount
        var curves: (training: [Double], validation: [Double]) = ([], [])
        for member in 0..<count {
            var trainer = ObserverTrainer(
                observer: observer, seed: seed &+ UInt64(member) &* 7919, initial: start?.members[member], positiveWeight: positiveWeight
            )
            let stop = { (value: Double) in progress((Double(member) + value) / Double(count)) }
            guard let result = trainer.run(training, validation: validation, epochs: epochs, progress: stop) else { return nil }
            observer.members.append(result.parameters)
            if member == 0 { curves = (result.training, result.validation) }
        }
        observer.report = ObserverTrainingReport(
            samples: usable.count, validationSamples: validation.count, agreement: observer.agreement(validation),
            trainingLoss: curves.training, validationLoss: curves.validation
        )
        return observer
    }

    private func agreement(_ samples: [ObserverSample]) -> Double? {
        guard !samples.isEmpty else { return nil }
        var hits = 0, total = 0
        for sample in samples {
            for (index, (answer, truth)) in zip(answers(sample.pixels), sample.answers).enumerated() where sample.known?[index] ?? true {
                total += 1
                if (answer > 0) == truth { hits += 1 }
            }
        }
        return total > 0 ? Double(hits) / Double(total) : nil
    }

    private mutating func fitNormalization(_ samples: [ObserverSample]) {
        let plane = height * width
        for channel in 0..<3 {
            var sum = 0.0, squares = 0.0
            for sample in samples {
                for index in channel * plane..<(channel + 1) * plane {
                    let value = Double(sample.pixels[index]) / 255
                    sum += value
                    squares += value * value
                }
            }
            let count = Double(samples.count * plane)
            let average = sum / count
            mean[channel] = Float(average)
            scale[channel] = Float(1 / ((squares / count - average * average).squareRoot() + 0.02))
        }
    }

    fileprivate func input(_ batch: [ObserverSample]) -> [Float] { normalized(batch.map(\.pixels)) }
}

/// Sizes of the observer's layers, and where each layer's parameters sit in the flat parameter array.
struct ObserverShape: Sendable {
    let height: Int
    let width: Int
    let channels: [Int]
    let hidden: Int
    let outputs: Int

    /// Weights [out][in * 9] then biases [out], for each conv layer.
    var convOffsets: [(weights: Int, biases: Int)] {
        var offset = 0, input = 3
        return channels.map { output in
            defer { offset += output * input * 9 + output; input = output }
            return (offset, offset + output * input * 9)
        }
    }

    var finalHeight: Int { height >> channels.count }
    var finalWidth: Int { width >> channels.count }
    var flatCount: Int { (channels.last ?? 3) * finalHeight * finalWidth }
    var hiddenOffset: Int { convOffsets.last.map { $0.biases + channels[channels.count - 1] } ?? 0 }
    var outputOffset: Int { hiddenOffset + hidden * flatCount + hidden }
    var parameterCount: Int { outputOffset + outputs * hidden + outputs }

    func initialParameters(seed: UInt64) -> [Float] {
        var generator = SeededGenerator(seed: seed)
        var parameters = [Float](repeating: 0, count: parameterCount)
        var input = 3
        for (layer, output) in channels.enumerated() {
            let spread = (2 / Float(input * 9)).squareRoot()
            for index in 0..<output * input * 9 { parameters[convOffsets[layer].weights + index] = generator.nextNormal() * spread }
            input = output
        }
        let hiddenSpread = (2 / Float(flatCount)).squareRoot()
        for index in 0..<hidden * flatCount { parameters[hiddenOffset + index] = generator.nextNormal() * hiddenSpread }
        let outputSpread = (1 / Float(hidden)).squareRoot()
        for index in 0..<outputs * hidden { parameters[outputOffset + index] = generator.nextNormal() * outputSpread }
        return parameters
    }
}

/// One forward (and backward) pass over a batch, keeping what the backward pass needs.
struct ObserverPass {
    let shape: ObserverShape
    let batch: Int
    /// Per conv layer: the unfolded input (im2col) and the activation after ReLU, before pooling.
    private var columns: [[Float]] = []
    private var activations: [[Float]] = []
    /// Per conv layer: for each pooled cell, the index of the winning cell in the activation.
    private var winners: [[Int32]] = []
    private var flat: [Float] = []
    private var hidden: [Float] = []

    init(shape: ObserverShape, batch: Int) {
        self.shape = shape
        self.batch = batch
    }

    /// The logits laid out [sample][output]. `input` is [channel][sample][row][column].
    mutating func forward(_ input: [Float], parameters: [Float]) -> [Float] {
        columns = []; activations = []; winners = []
        var current = input, height = shape.height, width = shape.width, channelsIn = 3
        for (layer, channelsOut) in shape.channels.enumerated() {
            let positions = batch * height * width
            let column = Self.unfold(current, channels: channelsIn, batch: batch, height: height, width: width)
            var output = [Float](repeating: 0, count: channelsOut * positions)
            let offsets = shape.convOffsets[layer]
            parameters.withUnsafeBufferPointer { weights in
                Matrix.multiply(
                    weights.baseAddress! + offsets.weights, column, into: &output,
                    rows: channelsOut, columns: positions, inner: channelsIn * 9
                )
                for channel in 0..<channelsOut {
                    let bias = weights[offsets.biases + channel]
                    for index in channel * positions..<(channel + 1) * positions { output[index] = max(0, output[index] + bias) }
                }
            }
            let (pooled, winner) = Self.pool(output, channels: channelsOut, batch: batch, height: height, width: width)
            columns.append(column); activations.append(output); winners.append(winner)
            current = pooled; channelsIn = channelsOut; height /= 2; width /= 2
        }
        // Flatten to [feature][sample], feature = (channel, row, column).
        let plane = height * width, features = shape.flatCount
        flat = [Float](repeating: 0, count: features * batch)
        for channel in 0..<channelsIn {
            for sample in 0..<batch {
                for cell in 0..<plane { flat[(channel * plane + cell) * batch + sample] = current[(channel * batch + sample) * plane + cell] }
            }
        }
        hidden = [Float](repeating: 0, count: shape.hidden * batch)
        var logits = [Float](repeating: 0, count: shape.outputs * batch)
        parameters.withUnsafeBufferPointer { weights in
            Matrix.multiply(weights.baseAddress! + shape.hiddenOffset, flat, into: &hidden, rows: shape.hidden, columns: batch, inner: features)
            let biases = shape.hiddenOffset + shape.hidden * features
            for unit in 0..<shape.hidden {
                for sample in 0..<batch { hidden[unit * batch + sample] = max(0, hidden[unit * batch + sample] + weights[biases + unit]) }
            }
            Matrix.multiply(weights.baseAddress! + shape.outputOffset, hidden, into: &logits, rows: shape.outputs, columns: batch, inner: shape.hidden)
            let outputBiases = shape.outputOffset + shape.outputs * shape.hidden
            for output in 0..<shape.outputs {
                for sample in 0..<batch { logits[output * batch + sample] += weights[outputBiases + output] }
            }
        }
        // [output][sample] -> [sample][output]
        var bySample = [Float](repeating: 0, count: logits.count)
        for output in 0..<shape.outputs { for sample in 0..<batch { bySample[sample * shape.outputs + output] = logits[output * batch + sample] } }
        return bySample
    }

    /// Gradient of the summed loss by the parameters, from the gradient by the logits ([sample][output]).
    mutating func backward(_ logitGradient: [Float], parameters: [Float]) -> [Float] {
        var gradient = [Float](repeating: 0, count: shape.parameterCount)
        let features = shape.flatCount
        var slope = [Float](repeating: 0, count: shape.outputs * batch)
        for sample in 0..<batch { for output in 0..<shape.outputs { slope[output * batch + sample] = logitGradient[sample * shape.outputs + output] } }
        var hiddenSlope = [Float](repeating: 0, count: shape.hidden * batch)
        var flatSlope = [Float](repeating: 0, count: features * batch)
        parameters.withUnsafeBufferPointer { weights in
            gradient.withUnsafeMutableBufferPointer { target in
                // Output layer.
                Matrix.multiplyTransposingRight(slope, hidden, into: target.baseAddress! + shape.outputOffset, rows: shape.outputs, columns: shape.hidden, inner: batch)
                let outputBiases = shape.outputOffset + shape.outputs * shape.hidden
                for output in 0..<shape.outputs { for sample in 0..<batch { target[outputBiases + output] += slope[output * batch + sample] } }
                Matrix.multiplyTransposingLeft(weights.baseAddress! + shape.outputOffset, slope, into: &hiddenSlope, rows: shape.hidden, columns: batch, inner: shape.outputs)
                for index in hiddenSlope.indices where hidden[index] <= 0 { hiddenSlope[index] = 0 }
                // Hidden layer.
                Matrix.multiplyTransposingRight(hiddenSlope, flat, into: target.baseAddress! + shape.hiddenOffset, rows: shape.hidden, columns: features, inner: batch)
                let hiddenBiases = shape.hiddenOffset + shape.hidden * features
                for unit in 0..<shape.hidden { for sample in 0..<batch { target[hiddenBiases + unit] += hiddenSlope[unit * batch + sample] } }
                Matrix.multiplyTransposingLeft(weights.baseAddress! + shape.hiddenOffset, hiddenSlope, into: &flatSlope, rows: features, columns: batch, inner: shape.hidden)
            }
        }
        // Back to [channel][sample][row][column] of the last pooled layer.
        var height = shape.finalHeight, width = shape.finalWidth
        let last = shape.channels.last ?? 3
        var pooledSlope = [Float](repeating: 0, count: last * batch * height * width)
        let plane = height * width
        for channel in 0..<last {
            for sample in 0..<batch {
                for cell in 0..<plane { pooledSlope[(channel * batch + sample) * plane + cell] = flatSlope[(channel * plane + cell) * batch + sample] }
            }
        }
        for layer in stride(from: shape.channels.count - 1, through: 0, by: -1) {
            let channelsOut = shape.channels[layer], channelsIn = layer == 0 ? 3 : shape.channels[layer - 1]
            height *= 2; width *= 2
            let positions = batch * height * width
            // Unpool, then through the ReLU.
            var slopeOut = [Float](repeating: 0, count: channelsOut * positions)
            for (cell, winner) in winners[layer].enumerated() { slopeOut[Int(winner)] += pooledSlope[cell] }
            let activation = activations[layer]
            for index in slopeOut.indices where activation[index] <= 0 { slopeOut[index] = 0 }
            let offsets = shape.convOffsets[layer]
            gradient.withUnsafeMutableBufferPointer { target in
                Matrix.multiplyTransposingRight(slopeOut, columns[layer], into: target.baseAddress! + offsets.weights, rows: channelsOut, columns: channelsIn * 9, inner: positions)
                for channel in 0..<channelsOut {
                    var sum: Float = 0
                    for index in channel * positions..<(channel + 1) * positions { sum += slopeOut[index] }
                    target[offsets.biases + channel] += sum
                }
            }
            guard layer > 0 else { break }
            var columnSlope = [Float](repeating: 0, count: channelsIn * 9 * positions)
            parameters.withUnsafeBufferPointer { weights in
                Matrix.multiplyTransposingLeft(weights.baseAddress! + offsets.weights, slopeOut, into: &columnSlope, rows: channelsIn * 9, columns: positions, inner: channelsOut)
            }
            pooledSlope = Self.fold(columnSlope, channels: channelsIn, batch: batch, height: height, width: width)
        }
        return gradient
    }

    /// im2col for a 3 spot 3 kernel with padding 1: [channel * 9 + tap][sample][row][column].
    static func unfold(_ input: [Float], channels: Int, batch: Int, height: Int, width: Int) -> [Float] {
        let plane = height * width, positions = batch * plane
        var column = [Float](repeating: 0, count: channels * 9 * positions)
        input.withUnsafeBufferPointer { source in
            column.withUnsafeMutableBufferPointer { target in
                for channel in 0..<channels {
                    for tap in 0..<9 {
                        let deltaY = tap / 3 - 1, deltaX = tap % 3 - 1
                        let row = (channel * 9 + tap) * positions
                        for sample in 0..<batch {
                            let origin = (channel * batch + sample) * plane, destination = row + sample * plane
                            for line in max(0, -deltaY)..<min(height, height - deltaY) {
                                let sourceRow = origin + (line + deltaY) * width + deltaX, targetRow = destination + line * width
                                for spot in max(0, -deltaX)..<min(width, width - deltaX) { target[targetRow + spot] = source[sourceRow + spot] }
                            }
                        }
                    }
                }
            }
        }
        return column
    }

    /// The reverse of `unfold`, adding up the slopes of the taps that read the same input cell.
    static func fold(_ column: [Float], channels: Int, batch: Int, height: Int, width: Int) -> [Float] {
        let plane = height * width, positions = batch * plane
        var input = [Float](repeating: 0, count: channels * positions)
        column.withUnsafeBufferPointer { source in
            input.withUnsafeMutableBufferPointer { target in
                for channel in 0..<channels {
                    for tap in 0..<9 {
                        let deltaY = tap / 3 - 1, deltaX = tap % 3 - 1
                        let row = (channel * 9 + tap) * positions
                        for sample in 0..<batch {
                            let destination = (channel * batch + sample) * plane, origin = row + sample * plane
                            for line in max(0, -deltaY)..<min(height, height - deltaY) {
                                let targetRow = destination + (line + deltaY) * width + deltaX, sourceRow = origin + line * width
                                for spot in max(0, -deltaX)..<min(width, width - deltaX) { target[targetRow + spot] += source[sourceRow + spot] }
                            }
                        }
                    }
                }
            }
        }
        return input
    }

    /// 2 spot 2 max pooling; also returns, for each pooled cell, the index of the cell it took.
    static func pool(_ input: [Float], channels: Int, batch: Int, height: Int, width: Int) -> ([Float], [Int32]) {
        let outHeight = height / 2, outWidth = width / 2
        var output = [Float](repeating: 0, count: channels * batch * outHeight * outWidth)
        var winner = [Int32](repeating: 0, count: output.count)
        for map in 0..<channels * batch {
            let origin = map * height * width, destination = map * outHeight * outWidth
            for line in 0..<outHeight {
                for spot in 0..<outWidth {
                    var best = origin + 2 * line * width + 2 * spot
                    for candidate in [best + 1, best + width, best + width + 1] where input[candidate] > input[best] { best = candidate }
                    output[destination + line * outWidth + spot] = input[best]
                    winner[destination + line * outWidth + spot] = Int32(best)
                }
            }
        }
        return (output, winner)
    }
}

/// Trains one member: AdamW on the mean binary cross-entropy, keeping the pass with the lowest held-out loss.
private struct ObserverTrainer {
    let observer: ScreenObserver
    let seed: UInt64
    /// Parameters to go on from; nil starts from fresh ones.
    let initial: [Float]?
    let positiveWeight: Float

    init(observer: ScreenObserver, seed: UInt64, initial: [Float]? = nil, positiveWeight: Float = 1) {
        self.observer = observer
        self.seed = seed
        self.initial = initial
        self.positiveWeight = positiveWeight
    }

    func run(
        _ samples: [ObserverSample], validation: [ObserverSample], epochs: Int, progress: (Double) -> Bool
    ) -> (parameters: [Float], training: [Double], validation: [Double])? {
        let shape = observer.shape
        var parameters = initial.flatMap { $0.count == shape.parameterCount ? $0 : nil } ?? shape.initialParameters(seed: seed)
        var optimizer = AdamW(count: parameters.count, rate: 2e-3)
        var generator = SeededGenerator(seed: seed &+ 17)
        var order = Array(samples.indices)
        var best: (loss: Double, parameters: [Float])?
        var trainingCurve: [Double] = [], validationCurve: [Double] = []
        let batchSize = 32
        for epoch in 0..<epochs {
            order.shuffle(using: &generator)
            var total = 0.0
            for start in stride(from: 0, to: order.count, by: batchSize) {
                let batch = order[start..<min(start + batchSize, order.count)].map { samples[$0] }
                var pass = ObserverPass(shape: shape, batch: batch.count)
                let logits = pass.forward(observer.input(batch), parameters: parameters)
                let (loss, slope) = Self.loss(logits, batch, share: 1 / Float(batch.count * shape.outputs), positiveWeight: positiveWeight)
                total += loss
                optimizer.step(&parameters, gradient: pass.backward(slope, parameters: parameters))
            }
            trainingCurve.append(total / Double(max(samples.count * shape.outputs, 1)))
            if !validation.isEmpty {
                let loss = meanLoss(validation, parameters: parameters)
                validationCurve.append(loss)
                if loss < best?.loss ?? .infinity { best = (loss, parameters) }
            }
            if !progress(Double(epoch + 1) / Double(epochs)) { return nil }
        }
        return (best?.parameters ?? parameters, trainingCurve, validationCurve)
    }

    private func meanLoss(_ samples: [ObserverSample], parameters: [Float]) -> Double {
        var total = 0.0
        for start in stride(from: 0, to: samples.count, by: 64) {
            let batch = Array(samples[start..<min(start + 64, samples.count)])
            var pass = ObserverPass(shape: observer.shape, batch: batch.count)
            total += Self.loss(pass.forward(observer.input(batch), parameters: parameters), batch, share: 1, positiveWeight: positiveWeight).loss
        }
        return total / Double(samples.count * observer.questions.count)
    }

    /// Summed binary cross-entropy of a batch over the known answers (a yes weighted by `positiveWeight`), and its
    /// gradient by the logits times `share`.
    static func loss(_ logits: [Float], _ batch: [ObserverSample], share: Float, positiveWeight: Float) -> (loss: Double, slope: [Float]) {
        let outputs = batch.first?.answers.count ?? 0
        var total = 0.0
        var slope = [Float](repeating: 0, count: logits.count)
        for (sample, item) in batch.enumerated() {
            for output in 0..<outputs where item.known?[output] ?? true {
                let logit = logits[sample * outputs + output]
                // softplus(z) = log(1 + e^z), stable for large |z|; the loss is softplus(-z) for a yes, softplus(z) for a no.
                let softplus = log1pf(expf(-abs(logit))) + max(logit, 0)
                let probability = 1 / (1 + expf(-logit))
                if item.answers[output] {
                    total += Double(positiveWeight * (softplus - logit))
                    slope[sample * outputs + output] = positiveWeight * (probability - 1) * share
                } else {
                    total += Double(softplus)
                    slope[sample * outputs + output] = probability * share
                }
            }
        }
        return (total, slope)
    }
}

/// Row-major matrix products, on Accelerate where there is one.
enum Matrix {
    /// C[rows x columns] = A[rows x inner] * B[inner x columns]
    static func multiply(_ left: UnsafePointer<Float>, _ right: [Float], into result: inout [Float], rows: Int, columns: Int, inner: Int) {
        #if canImport(Accelerate)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(rows), Int32(columns), Int32(inner),
                    1, left, Int32(inner), right, Int32(columns), 0, &result, Int32(columns))
        #else
        for row in 0..<rows {
            for column in 0..<columns { result[row * columns + column] = 0 }
            for step in 0..<inner {
                let value = left[row * inner + step]
                if value == 0 { continue }
                for column in 0..<columns { result[row * columns + column] += value * right[step * columns + column] }
            }
        }
        #endif
    }

    /// C[rows x columns] += A[rows x inner] * B[columns x inner]^T
    static func multiplyTransposingRight(_ left: [Float], _ right: [Float], into result: UnsafeMutablePointer<Float>, rows: Int, columns: Int, inner: Int) {
        #if canImport(Accelerate)
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(rows), Int32(columns), Int32(inner),
                    1, left, Int32(inner), right, Int32(inner), 1, result, Int32(columns))
        #else
        for row in 0..<rows {
            for column in 0..<columns {
                var sum: Float = 0
                for step in 0..<inner { sum += left[row * inner + step] * right[column * inner + step] }
                result[row * columns + column] += sum
            }
        }
        #endif
    }

    /// C[rows x columns] = A[inner x rows]^T * B[inner x columns]
    static func multiplyTransposingLeft(_ left: UnsafePointer<Float>, _ right: [Float], into result: inout [Float], rows: Int, columns: Int, inner: Int) {
        #if canImport(Accelerate)
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, Int32(rows), Int32(columns), Int32(inner),
                    1, left, Int32(rows), right, Int32(columns), 0, &result, Int32(columns))
        #else
        for index in result.indices { result[index] = 0 }
        for step in 0..<inner {
            for row in 0..<rows {
                let value = left[step * rows + row]
                if value == 0 { continue }
                for column in 0..<columns { result[row * columns + column] += value * right[step * columns + column] }
            }
        }
        #endif
    }
}
