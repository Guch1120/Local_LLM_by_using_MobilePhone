import CoreGraphics
import Foundation

/// The play controller's networks that learn from the screen: the observer of the learned observations, and the risk of
/// each move learned from game overs.
extension PlayController {
    /// Trains the observer of the `learned` observations on the model's own answers (the margins saved under `key`).
    /// False when training was stopped.
    func trainObserver(
        _ records: [PlayRecord], key: String, _ profile: PlayProfile, messages: inout [String]
    ) async -> Bool {
        let questions = Self.learnedQuestions(profile)
        guard !questions.isEmpty else { return true }
        status = "観察の網のために画面を読み込んでいます"
        let samples = await Self.observerSamples(records, key: key, profile, store: store)
        guard samples.count >= 10 else { return true }
        status = "観察の網を学習中（\(samples.count) 件）"
        guard let trained = await runTraining(progress: 0.85...0.95, { stop in
            ScreenObserver.train(samples: samples, questions: questions, progress: stop)
        }) else {
            status = "学習を中止しました。"
            return false
        }
        observer = trained
        try? await store.saveObserver(trained, profile.id)
        if let run = trained.report.map({ Self.trainingRun($0) }) { await recordTraining(run, profile) }
        let agreement = trained.report?.agreement.map { "、モデルとの一致率 \(Int($0 * 100))%" } ?? ""
        messages.append("観察の網 \(samples.count) 件\(agreement)")
        return true
    }

    // MARK: Risk learned from game overs

    static let riskName = "risk"
    /// How much a move's risk lowers its score: score + weight x log(1 - risk). At risk 0.5 a move loses about 2 of the
    /// model's score (whose spread between moves is usually below 1); at 0.05, little.
    static let riskWeight = 3.0
    /// A move counts as risky when the game ended within this many seconds of game time after it.
    static let riskHorizon = 0.5

    /// The model's scores with each move's risk taken off; unchanged without a trained risk network for these actions.
    func riskAdjusted(_ scores: [Double], _ image: CGImage, _ profile: PlayProfile) -> [Double] {
        guard profile.learnsFromGameOver, let risk, risk.questions == profile.actionIDs, scores.count == risk.questions.count,
              let pixels = PixelGrid.planes(image, height: risk.height, width: risk.width) else { return scores }
        let logits = risk.answers(pixels)
        guard logits.count == scores.count else { return scores }
        return zip(scores, logits).map { score, logit in
            score + Self.riskWeight * log(max(1e-4, 1 - 1 / (1 + exp(-Double(logit)))))
        }
    }

    /// Trains the risk network on the model's moves in finished games: a move is risky when the game ended within
    /// `riskHorizon` of game time after it. `quick` goes on from the current network with two passes over all the kept
    /// games (after every game; only the newest games would make it forget the rest); otherwise trains from scratch. Returns the line for the status, nil when nothing was done.
    func trainRisk(_ profile: PlayProfile, quick: Bool) async -> String? {
        let previous = quick ? risk : nil
        status = "ゲームオーバーから危険な操作を学ぶための画面を読み込んでいます"
        let samples = await Self.riskSamples(
            await store.records(profile.id), profile, store: store, limit: 4000
        )
        guard samples.count >= 50 else { return nil }
        status = "危険な操作を学習中（\(samples.count) 件）"
        let questions = profile.actionIDs
        guard let trained = await runTraining(progress: 0.95...1, { stop in
            ScreenObserver.train(
                samples: samples, questions: questions, memberCount: 2, epochs: previous == nil ? 10 : 2, previous: previous,
                progress: stop
            )
        }) else { return nil }
        risk = trained
        try? await store.saveObserver(trained, profile.id, name: Self.riskName)
        if let report = trained.report { await recordTraining(Self.trainingRun(report, network: Self.riskName), profile) }
        let agreement = trained.report?.agreement.map { "、当たり \(Int($0 * 100))%" } ?? ""
        return "危険な操作 \(samples.count) 件\(agreement)"
    }

    /// The newest `limit` moves of the model in games that ended (the last move's reward is negative), oldest first, with
    /// only the outcome of the move that was made known.
    static func riskSamples(_ records: [PlayRecord], _ profile: PlayProfile, store: ExperienceStore, limit: Int) async -> [ObserverSample] {
        let actions = profile.actionIDs
        let horizon = riskHorizon / profile.pageSpeed
        var labelled: [(record: PlayRecord, risky: Bool)] = []
        for (_, moves) in Dictionary(grouping: records.filter { $0.source == .model }, by: \.episode) {
            let ordered = moves.sorted { $0.time < $1.time }
            guard let last = ordered.last, last.reward < 0 else { continue }
            labelled += ordered.map { ($0, last.time.timeIntervalSince($0.time) <= horizon) }
        }
        labelled = Array(labelled.sorted { $0.record.time < $1.record.time }.suffix(limit))
        var samples: [ObserverSample] = []
        for (record, risky) in labelled {
            guard let action = actions.firstIndex(of: record.action),
                  let jpeg = await store.image(record.id, profile.id), let image = PixelGrid.values(jpeg: jpeg)?.image,
                  let pixels = PixelGrid.planes(image, height: ScreenObserver.defaultHeight, width: ScreenObserver.defaultWidth)
            else { continue }
            samples.append(ObserverSample(
                pixels: pixels, answers: actions.indices.map { $0 == action && risky }, known: actions.indices.map { $0 == action }
            ))
        }
        return samples
    }
}
