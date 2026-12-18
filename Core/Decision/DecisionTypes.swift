import Foundation

/// A typed question for a decision model, in the form of the System One API (TypeSafe Jev and the open models
/// that follow it): the model reads a state and answers from one forward pass, without generating text.
struct DecisionQuestion: Sendable, Equatable {
    enum Kind: String, Sendable {
        case choice
        /// Yes or no; the options are `true` and `false`.
        case noul
        /// Ordered levels, lowest first; the option keys are the level numbers.
        case score
    }

    struct Option: Sendable, Equatable {
        let key: String
        var description: String?
    }

    let id: String
    let kind: Kind
    let instructions: String
    let options: [Option]

    static func yesNo(id: String, _ instructions: String) -> DecisionQuestion {
        DecisionQuestion(id: id, kind: .noul, instructions: instructions, options: [Option(key: "true"), Option(key: "false")])
    }
}

struct DecisionRequest: Sendable {
    let id: String
    let model: String
    /// What the model has to judge, as text. nil when the images are the whole state.
    let state: String?
    let images: [ImageInput]
    let question: DecisionQuestion
    /// Also return the features that the on-device learning uses.
    var wantsFeatures = false
    /// Run the language model on the Neural Engine, with the Core ML model in Application Support/CoreML/<name>
    /// (LiquidAI d1 only; others, or a prompt too long for it, stay on llama.cpp).
    var neuralEngineModel: String?
}

struct DecisionResult: Sendable {
    /// One score per option, in the order of the question, already divided by the model's temperature.
    let scores: [Double]
    /// Empty unless the request asked for them.
    var features: [Float] = []
    var promptTokens = 0
    var encodeMilliseconds = 0.0
    var decodeMilliseconds = 0.0

    var probabilities: [Double] { Self.softmax(scores) }

    static func softmax(_ scores: [Double]) -> [Double] {
        guard let maximum = scores.max() else { return [] }
        let exponentials = scores.map { exp($0 - maximum) }
        let sum = exponentials.reduce(0, +)
        return exponentials.map { $0 / sum }
    }
}
