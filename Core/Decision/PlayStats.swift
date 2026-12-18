import Foundation

/// The end of one game, kept so that the scores can be compared over time and between ways of choosing.
struct GameResult: Codable, Sendable, Equatable, Identifiable {
    /// How the actions of the game were chosen.
    enum Policy: String, Codable, Sendable, CaseIterable {
        /// The decision model alone.
        case model
        /// The model, corrected by the network learned for the game.
        case corrected
        /// The fast mode's network alone, without the model.
        case fast
        /// Every action at random: the baseline to beat.
        case random

        var title: String {
            switch self {
            case .model: return "モデルのみ"
            case .corrected: return "学習した補正あり"
            case .fast: return "高速モード"
            case .random: return "ランダム"
            }
        }
    }

    var id = UUID()
    let time: Date
    let score: Double?
    let steps: Int
    let policy: Policy
    let model: String?
    /// Examples the network in use was trained on; nil without a network.
    let trainedSamples: Int?
    /// Mean milliseconds per move spent in each part of a step (see `GameTracker.lap`); nil in games before it was kept.
    var phaseMilliseconds: [String: Double]?
}

/// One training of a game's network, with its loss curves.
struct TrainingRun: Codable, Sendable, Equatable, Identifiable {
    var id = UUID()
    let time: Date
    /// "network" corrects the model; "grid" is the fast mode's.
    let network: String
    let samples: Int
    let validationSamples: Int
    let passes: Int
    let trainingLoss: [Double]
    let validationLoss: [Double]
    let baselineAccuracy: Double?
    let learnedAccuracy: Double?
    /// The pass whose network was kept (lowest held-out loss); nil when the last was.
    var keptPass: Int?

    init(network: String, report: PolicyTrainingReport, time: Date = Date()) {
        self.time = time
        self.network = network
        samples = report.samples
        validationSamples = report.validationSamples
        passes = report.passes
        trainingLoss = report.trainingLoss
        validationLoss = report.validationLoss
        baselineAccuracy = report.baselineAccuracy
        learnedAccuracy = report.learnedAccuracy
        keptPass = report.keptPass
    }

    /// The pass each point of a curve of `count` points stands for.
    func pass(_ index: Int, of count: Int) -> Double {
        count > 1 ? Double(index) * Double(passes) / Double(count - 1) : 0
    }
}

enum PlayStats {
    /// The mean of each value and the `window - 1` before it (fewer at the start).
    static func movingAverage(_ values: [Double], window: Int) -> [Double] {
        guard window > 1 else { return values }
        var sum = 0.0
        return values.indices.map { index in
            sum += values[index]
            if index >= window { sum -= values[index - window] }
            return sum / Double(min(index + 1, window))
        }
    }

    /// Mean and standard error of the mean.
    static func summary(_ values: [Double]) -> (mean: Double, standardError: Double)? {
        guard !values.isEmpty else { return nil }
        let mean = values.reduce(0, +) / Double(values.count)
        guard values.count > 1 else { return (mean, 0) }
        let variance = values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(values.count - 1)
        return (mean, (variance / Double(values.count)).squareRoot())
    }
}

/// Follows one game while the model plays: how many moves, how they were chosen, and whether a rising score has stopped.
struct GameTracker {
    private(set) var steps = 0
    private(set) var policy = GameResult.Policy.model
    private(set) var trainedSamples: Int?
    /// When the score last rose, and the first look after that which found it unchanged: a crash came before that look.
    private var scoreRose: Date?
    private var scoreStill: Date?
    private var moves: [(id: UUID, time: Date)] = []
    private var lapStarted: Date?
    private var phases: [String: Double] = [:]

    /// Ends one part of a step and starts the next: the time since the last lap goes to `phase`.
    mutating func lap(_ phase: String, at now: Date = Date()) {
        if let started = lapStarted { add(phase, milliseconds: now.timeIntervalSince(started) * 1000) }
        lapStarted = now
    }

    /// Ends the decision part, with the model's own split of it: the picture (image encoder) and the text (language model).
    mutating func lapDecision(image: Double, text: Double) {
        lap("decide")
        add("decide.image", milliseconds: image)
        add("decide.text", milliseconds: text)
    }

    /// Counts time measured elsewhere, such as inside the model.
    mutating func add(_ phase: String, milliseconds: Double) {
        phases[phase, default: 0] += milliseconds
    }

    mutating func observe(score: Double?, previous: Double?, at now: Date = Date()) {
        if let score, score > 0, score != previous {
            (scoreRose, scoreStill) = (now, nil)
        } else if scoreRose != nil, scoreStill == nil {
            scoreStill = now
        }
    }

    /// True when the score rose before but has not changed for `milliseconds` (0: never).
    func stalled(after milliseconds: Int, at now: Date = Date()) -> Bool {
        guard milliseconds > 0, scoreStill != nil, let rose = scoreRose else { return false }
        return now.timeIntervalSince(rose) * 1000 >= Double(milliseconds)
    }

    /// For a stalled score: the moves made after the crash, which taught nothing, and the last one before it.
    func crash() -> (after: Set<UUID>, last: UUID?) {
        guard let still = scoreStill else { return ([], moves.last?.id) }
        return (Set(moves.filter { $0.time > still }.map(\.id)), moves.last { $0.time <= still }?.id)
    }

    mutating func moved(_ id: UUID, at time: Date, policy: GameResult.Policy, trainedSamples: Int?) {
        steps += 1
        moves.append((id, time))
        self.policy = policy
        self.trainedSamples = trainedSamples
    }

    /// The game's line in the history; nil when no move was made.
    func result(score: Double?, model: String?, at time: Date = Date()) -> GameResult? {
        guard steps > 0 else { return nil }
        let perMove = phases.mapValues { $0 / Double(steps) }
        return GameResult(
            time: time, score: score, steps: steps, policy: policy, model: model, trainedSamples: trainedSamples,
            phaseMilliseconds: perMove.isEmpty ? nil : perMove
        )
    }
}
