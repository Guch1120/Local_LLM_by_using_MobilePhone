import Foundation
#if canImport(Accelerate)
import Accelerate
#endif

/// One training example: what was seen, what was done, and how much it should be repeated (or avoided).
struct PolicySample: Sendable {
    let features: [Float]
    /// The decision model's own scores for the actions, best understood as its opinion before any learning.
    let prior: [Float]
    let action: Int
    /// 1 for a human demonstration; for the model's own play, positive when it went better than usual and negative when worse.
    let weight: Float
    /// A person's action: the closest thing to a right answer, so it is also what the held-out check compares with.
    var demonstration = false
}

struct PolicyTrainingReport: Sendable, Equatable {
    let samples: Int
    let validationSamples: Int
    /// Share of the held-out good examples where the first choice matches, before and after learning.
    let baselineAccuracy: Double?
    let learnedAccuracy: Double?
    /// Mean loss on the training examples, before training and after each pass (at most 100 points, evenly spaced).
    var trainingLoss: [Double] = []
    /// The same on the held-out examples; empty when none were held out.
    var validationLoss: [Double] = []
    /// Passes over the training examples.
    var passes = 0
    /// The pass whose network was kept: the one with the lowest held-out loss, when enough examples were held out.
    var keptPass: Int?
}

/// A small network that corrects a decision model's scores for one game, trained on the phone.
///
/// final score = `priorScale` x (the model's score) + two-layer network(features). The output layer starts at zero, so an
/// untrained network plays exactly like the model. Training touches only this network, never the model's weights.
struct PolicyNetwork: Codable, Sendable, Equatable {
    static let priorScale: Float = 0.5

    let actions: [String]
    let featureKey: String
    let inputSize: Int
    let hiddenSize: Int
    private(set) var mean: [Float]
    private(set) var scale: [Float]
    /// hidden weights (row per hidden unit), hidden biases, output weights (row per action), output biases.
    private(set) var parameters: [Float]
    private(set) var trainedSamples = 0

    private var outputWeights: Int { inputSize * hiddenSize + hiddenSize }
    private var outputBiases: Int { outputWeights + actions.count * hiddenSize }

    init(actions: [String], featureKey: String, inputSize: Int, hiddenSize: Int = 128, seed: UInt64 = 1) {
        self.actions = actions
        self.featureKey = featureKey
        self.inputSize = inputSize
        self.hiddenSize = hiddenSize
        mean = [Float](repeating: 0, count: inputSize)
        scale = [Float](repeating: 1, count: inputSize)
        var generator = SeededGenerator(seed: seed)
        parameters = (0..<inputSize * hiddenSize).map { _ in generator.nextNormal() }
            + [Float](repeating: 0, count: hiddenSize + actions.count * hiddenSize + actions.count)
    }

    /// Final scores for the actions. Falls back to the model's scores when the input does not fit this network.
    func scores(features: [Float], prior: [Float]) -> [Double] {
        guard features.count == inputSize, prior.count == actions.count else { return prior.map(Double.init) }
        var hidden = [Float](repeating: 0, count: hiddenSize)
        return forward(normalized(features), prior: prior, hidden: &hidden).map(Double.init)
    }

    private func normalized(_ features: [Float]) -> [Float] {
        var result = features
        for index in result.indices { result[index] = (result[index] - mean[index]) * scale[index] }
        return result
    }

    private func forward(_ input: [Float], prior: [Float], hidden: inout [Float]) -> [Float] {
        let average = prior.reduce(0, +) / Float(max(prior.count, 1))
        return parameters.withUnsafeBufferPointer { weights in
            input.withUnsafeBufferPointer { values in
                for unit in 0..<hiddenSize {
                    let sum = VectorMath.dot(weights.baseAddress! + unit * inputSize, values.baseAddress!, inputSize)
                    hidden[unit] = max(0, sum + weights[inputSize * hiddenSize + unit])
                }
            }
            return hidden.withUnsafeBufferPointer { values in
                actions.indices.map { action in
                    Self.priorScale * (prior[action] - average) + weights[outputBiases + action]
                        + VectorMath.dot(weights.baseAddress! + outputWeights + action * hiddenSize, values.baseAddress!, hiddenSize)
                }
            }
        }
    }

    // MARK: Training

    /// Trains from scratch on all samples and reports how it does on examples that were held out.
    /// `progress` gets 0...1 and returns false to stop early.
    static func train(
        samples: [PolicySample], actions: [String], featureKey: String,
        epochs: Int = 60, seed: UInt64 = 1, progress: (Double) -> Bool = { _ in true }
    ) -> (network: PolicyNetwork, report: PolicyTrainingReport)? {
        guard let inputSize = samples.first?.features.count else { return nil }
        let usable = samples.filter {
            $0.features.count == inputSize && $0.prior.count == actions.count && actions.indices.contains($0.action) && $0.weight != 0
        }
        guard !usable.isEmpty else { return nil }
        let (training, validation) = split(balanced(usable))
        var network = PolicyNetwork(actions: actions, featureKey: featureKey, inputSize: inputSize, seed: seed)
        network.fitNormalization(training)
        let untrained = network
        guard let curves = network.optimize(training, validation: validation, epochs: epochs, seed: seed, progress: progress)
        else { return nil }
        let keptPass = network.keepBest(curves)
        network.trainedSamples = usable.count
        return (network, PolicyTrainingReport(
            samples: usable.count, validationSamples: validation.count,
            baselineAccuracy: untrained.accuracy(validation), learnedAccuracy: network.accuracy(validation),
            trainingLoss: thinned(curves.training), validationLoss: thinned(curves.validation), passes: curves.training.count - 1,
            keptPass: keptPass
        ))
    }

    /// Fewer held-out examples than this say too little to choose a pass by; the last pass is kept then.
    static let examplesToChoosePass = 30

    /// At most `limit` points of a curve, evenly spaced, keeping the first and the last.
    static func thinned(_ values: [Double], limit: Int = 100) -> [Double] {
        guard values.count > limit else { return values }
        return (0..<limit).map { values[$0 * (values.count - 1) / (limit - 1)] }
    }

    /// The loss of one example: -log p(action) for a positive weight, -log(1 - p(action)) for a negative one, times |weight|.
    static func loss(scores: [Float], action: Int, weight: Float) -> Double {
        let probability = DecisionResult.softmax(scores.map(Double.init))[action]
        return Double(abs(weight)) * -log(max(weight >= 0 ? probability : 1 - probability, 1e-6))
    }

    /// Weighted mean loss over examples.
    private func meanLoss(_ samples: [PolicySample], inputs: [[Float]]) -> Double {
        var hidden = [Float](repeating: 0, count: hiddenSize)
        var total = 0.0, weights = 0.0
        for (sample, input) in zip(samples, inputs) {
            total += Self.loss(scores: forward(input, prior: sample.prior, hidden: &hidden), action: sample.action, weight: sample.weight)
            weights += Double(abs(sample.weight))
        }
        return weights > 0 ? total / weights : 0
    }

    /// Demonstrations are few next to the model's own play; they get as much weight in all as the play has, at most 10 each.
    static func balanced(_ samples: [PolicySample]) -> [PolicySample] {
        let demonstrations = samples.filter(\.demonstration).count
        guard demonstrations > 0 else { return samples }
        let play = samples.filter { !$0.demonstration }.reduce(Float(0)) { $0 + abs($1.weight) }
        let factor = min(10, max(1, play / Float(demonstrations)))
        return samples.map { sample in
            guard sample.demonstration else { return sample }
            return PolicySample(
                features: sample.features, prior: sample.prior, action: sample.action, weight: sample.weight * factor,
                demonstration: true
            )
        }
    }

    /// Holds out the newest examples: neighbours in time look alike, so a random split would flatter the result. With
    /// enough demonstrations, the newest fifth of them is the check; otherwise the newest 15% of the good examples.
    static func split(_ samples: [PolicySample]) -> (training: [PolicySample], validation: [PolicySample]) {
        let demonstrations = samples.indices.filter { samples[$0].demonstration }
        let held: [Int]
        if demonstrations.count >= 10 {
            held = Array(demonstrations.suffix(demonstrations.count / 5))
        } else {
            held = samples.count >= 40 ? Array(samples.indices.suffix(samples.count * 15 / 100)) : []
        }
        let heldSet = Set(held)
        let training = samples.indices.filter { !heldSet.contains($0) }.map { samples[$0] }
        return (training, held.map { samples[$0] }.filter { $0.weight > 0 })
    }

    private func accuracy(_ samples: [PolicySample]) -> Double? {
        guard !samples.isEmpty else { return nil }
        let hits = samples.filter { sample in
            let scores = scores(features: sample.features, prior: sample.prior)
            return scores.indices.max { scores[$0] < scores[$1] } == sample.action
        }
        return Double(hits.count) / Double(samples.count)
    }

    private mutating func fitNormalization(_ samples: [PolicySample]) {
        let count = Float(samples.count)
        var sums = [Float](repeating: 0, count: inputSize), squares = sums
        for sample in samples { for index in 0..<inputSize { sums[index] += sample.features[index] } }
        mean = sums.map { $0 / count }
        for sample in samples {
            for index in 0..<inputSize {
                let difference = sample.features[index] - mean[index]
                squares[index] += difference * difference
            }
        }
        // Dividing by the square root of the input size keeps the hidden units at unit scale.
        let shrink = 1 / Float(inputSize).squareRoot()
        scale = squares.map { shrink / (($0 / count).squareRoot() + 0.02) }
    }

    /// AdamW on the weighted log-likelihood. Returns the loss curves (before training, then after each pass), or nil when
    /// `progress` asked to stop.
    private mutating func optimize(
        _ samples: [PolicySample], validation: [PolicySample], epochs: Int, seed: UInt64, progress: (Double) -> Bool
    ) -> (training: [Double], validation: [Double], best: [Float]?)? {
        let inputs = samples.map { normalized($0.features) }
        let checks = validation.map { normalized($0.features) }
        var trainingCurve = [meanLoss(samples, inputs: inputs)]
        var validationCurve = validation.isEmpty ? [] : [meanLoss(validation, inputs: checks)]
        // The parameters after the pass with the lowest held-out loss: training on longer only memorises the examples.
        let choosing = validation.count >= Self.examplesToChoosePass
        var best: (loss: Double, parameters: [Float])?
        var generator = SeededGenerator(seed: seed &+ 99)
        var order = Array(samples.indices)
        var optimizer = AdamW(count: parameters.count)
        var gradient = [Float](repeating: 0, count: parameters.count)
        var hidden = [Float](repeating: 0, count: hiddenSize)
        let batchSize = 32
        // Small sets get more passes, so that every set sees a useful number of updates.
        let passes = max(epochs, min(400, 600 * batchSize / max(samples.count, 1)))
        for epoch in 0..<passes {
            order.shuffle(using: &generator)
            var epochLoss = 0.0, epochWeight = 0.0
            for start in stride(from: 0, to: order.count, by: batchSize) {
                let batch = order[start..<min(start + batchSize, order.count)]
                for index in gradient.indices { gradient[index] = 0 }
                for index in batch {
                    let sample = samples[index]
                    let output = forward(inputs[index], prior: sample.prior, hidden: &hidden)
                    // Measured on the way, before each batch's update, as is usual for a training curve.
                    epochLoss += Self.loss(scores: output, action: sample.action, weight: sample.weight)
                    epochWeight += Double(abs(sample.weight))
                    let slope = Self.outputGradient(scores: output, action: sample.action, weight: sample.weight)
                    accumulate(slope, input: inputs[index], hidden: hidden, share: 1 / Float(batch.count), into: &gradient)
                }
                optimizer.step(&parameters, gradient: gradient)
            }
            trainingCurve.append(epochWeight > 0 ? epochLoss / epochWeight : 0)
            if !validation.isEmpty {
                let loss = meanLoss(validation, inputs: checks)
                validationCurve.append(loss)
                if choosing, loss < best?.loss ?? .infinity { best = (loss, parameters) }
            }
            if !progress(Double(epoch + 1) / Double(passes)) { return nil }
        }
        return (trainingCurve, validationCurve, best?.parameters)
    }

    /// Puts back the parameters of the best pass, and returns that pass (counted from 1); nil when the last was kept.
    private mutating func keepBest(_ curves: (training: [Double], validation: [Double], best: [Float]?)) -> Int? {
        guard let best = curves.best, curves.validation.count > 1 else { return nil }
        parameters = best
        let losses = curves.validation.dropFirst()
        return losses.indices.min { losses[$0] < losses[$1] }.map { $0 }
    }

    /// Derivative of the loss by the scores. A positive weight raises log p(action), a negative one raises log(1 - p(action)).
    static func outputGradient(scores: [Float], action: Int, weight: Float) -> [Float] {
        let probabilities = DecisionResult.softmax(scores.map(Double.init)).map { Float($0) }
        let strength: Float
        if weight >= 0 {
            strength = weight
        } else {
            strength = weight * min(probabilities[action] / max(1 - probabilities[action], 0.05), 5)
        }
        return probabilities.indices.map { strength * (probabilities[$0] - ($0 == action ? 1 : 0)) }
    }

    private func accumulate(_ slope: [Float], input: [Float], hidden: [Float], share: Float, into gradient: inout [Float]) {
        gradient.withUnsafeMutableBufferPointer { target in
            parameters.withUnsafeBufferPointer { weights in
                for action in actions.indices {
                    let amount = slope[action] * share
                    target[outputBiases + action] += amount
                    hidden.withUnsafeBufferPointer {
                        VectorMath.add($0.baseAddress!, times: amount, to: target.baseAddress! + outputWeights + action * hiddenSize, hiddenSize)
                    }
                }
                for unit in 0..<hiddenSize where hidden[unit] > 0 {
                    var amount: Float = 0
                    for action in actions.indices { amount += slope[action] * weights[outputWeights + action * hiddenSize + unit] }
                    amount *= share
                    target[inputSize * hiddenSize + unit] += amount
                    input.withUnsafeBufferPointer {
                        VectorMath.add($0.baseAddress!, times: amount, to: target.baseAddress! + unit * inputSize, inputSize)
                    }
                }
            }
        }
    }
}

/// AdamW with weight decay 0.01; the networks here are small enough to keep its state in plain arrays.
struct AdamW {
    private var first: [Float]
    private var second: [Float]
    private var steps = 0
    private let rate: Float
    private let decay: Float = 1e-2

    init(count: Int, rate: Float = 3e-3) {
        first = [Float](repeating: 0, count: count)
        second = first
        self.rate = rate
    }

    mutating func step(_ parameters: inout [Float], gradient: [Float]) {
        steps += 1
        let correction1 = 1 - powf(0.9, Float(steps)), correction2 = 1 - powf(0.999, Float(steps))
        let count = parameters.count, rate = rate, keep = 1 - rate * decay
        parameters.withUnsafeMutableBufferPointer { values in
            first.withUnsafeMutableBufferPointer { momentum in
                second.withUnsafeMutableBufferPointer { variance in
                    gradient.withUnsafeBufferPointer { slopes in
                        for index in 0..<count {
                            let slope = slopes[index]
                            momentum[index] = 0.9 * momentum[index] + 0.1 * slope
                            variance[index] = 0.999 * variance[index] + 0.001 * slope * slope
                            let update = (momentum[index] / correction1) / ((variance[index] / correction2).squareRoot() + 1e-8)
                            values[index] = values[index] * keep - rate * update
                        }
                    }
                }
            }
        }
    }
}

private enum VectorMath {
    @inline(__always)
    static func dot(_ left: UnsafePointer<Float>, _ right: UnsafePointer<Float>, _ count: Int) -> Float {
        #if canImport(Accelerate)
        var result: Float = 0
        vDSP_dotpr(left, 1, right, 1, &result, vDSP_Length(count))
        return result
        #else
        var result: Float = 0
        for index in 0..<count { result += left[index] * right[index] }
        return result
        #endif
    }

    @inline(__always)
    static func add(_ source: UnsafePointer<Float>, times factor: Float, to target: UnsafeMutablePointer<Float>, _ count: Int) {
        #if canImport(Accelerate)
        var factor = factor
        vDSP_vsma(source, 1, &factor, target, 1, target, 1, vDSP_Length(count))
        #else
        for index in 0..<count { target[index] += source[index] * factor }
        #endif
    }
}

/// Repeatable random numbers (SplitMix64), so that the same data trains the same network.
struct SeededGenerator: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var value = state
        value = (value ^ (value >> 30)) &* 0xBF58476D1CE4E5B9
        value = (value ^ (value >> 27)) &* 0x94D049BB133111EB
        return value ^ (value >> 31)
    }

    mutating func nextNormal() -> Float {
        let radius = (-2 * log(Float.random(in: Float.leastNormalMagnitude..<1, using: &self))).squareRoot()
        return radius * cos(2 * .pi * Float.random(in: 0..<1, using: &self))
    }
}
