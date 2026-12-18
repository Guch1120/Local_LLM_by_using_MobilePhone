import Foundation
import SwiftUI
import UIKit

/// Runs the Play tab: the model plays a page, a person demonstrates, and a small network learns from both.
@MainActor
final class PlayController: ObservableObject {
    enum Mode: Equatable {
        case idle
        /// The model chooses the actions.
        case playing
        /// A person plays and each input is saved with the screen before it.
        case recording
        /// The next touch on the page becomes a new action of the profile.
        case pickingAction
        case training
    }

    struct Choice: Identifiable, Equatable {
        let id: String
        let probability: Double
        let chosen: Bool
    }

    @Published private(set) var profiles: [PlayProfile] = []
    @Published var selectedID: UUID?
    @Published private(set) var mode = Mode.idle
    @Published private(set) var status = ""
    @Published private(set) var choices: [Choice] = []
    @Published private(set) var lastMilliseconds: Double?
    /// Where the last step's time went: taking the picture, and choosing.
    @Published private(set) var lastShotMilliseconds: Double?
    @Published private(set) var lastChoiceMilliseconds: Double?
    /// Inside the last decision: reading the picture (the image encoder) and the text (the language model).
    private var lastEncodeMilliseconds = 0.0
    private var lastDecodeMilliseconds = 0.0
    /// Whether the current play chooses with the fast mode's network alone.
    @Published private(set) var fastActive = false
    @Published private(set) var score: Double?
    @Published private(set) var steps = 0
    @Published private(set) var games = 0
    @Published private(set) var recentScores: [Double] = []
    @Published private(set) var humanRecords = 0
    @Published private(set) var modelRecords = 0
    @Published private(set) var trainingProgress: Double?
    @Published private(set) var report: PolicyTrainingReport?
    /// Whether the learned network is used for the current model and profile.
    @Published private(set) var networkActive = false
    /// The loaded model, nil when none is loaded.
    @Published private(set) var modelName: String?
    /// Every finished game and every training of the selected profile, oldest first, for the charts.
    @Published private(set) var gameHistory: [GameResult] = []
    @Published private(set) var trainingHistory: [TrainingRun] = []

    let page = PlayPage()
    private let store = ExperienceStore()
    private weak var appState: AppState?
    private var loop: Task<Void, Never>?
    private var network: PolicyNetwork?
    /// The fast mode's network, which reads only the colour grid.
    private var gridNetwork: PolicyNetwork?
    /// Networks that answer `learned` observations from the colour grid, by `observationNetworkName`.
    private var observationNetworks: [String: PolicyNetwork] = [:]
    private var nextEpisode = 1
    /// The newest screen while a person plays, and the one from just before their touch.
    private var latestShot: Shot?
    private var shotBeforeTouch: Shot?
    private var inputsSinceShot = 0
    private var backgroundObserver: NSObjectProtocol?
    private var overChecks = 0

    private struct Shot {
        let jpeg: Data
        let grid: [Float]
    }

    var profile: PlayProfile? { profiles.first { $0.id == selectedID } }

    init() {
        page.onTouchBegan = { [weak self] in self?.touchBegan() }
        page.onInput = { [weak self] input in self?.received(input) }
        backgroundObserver = NotificationCenter.default.addObserver(
            forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: .main
        ) { [weak self] _ in
            // Without the screen there is no GPU, and nothing to look at.
            MainActor.assumeIsolated { self?.stop() }
        }
    }

    func attach(_ appState: AppState) async {
        guard self.appState == nil else { return }
        self.appState = appState
        profiles = await store.loadProfiles()
        selectedID = selectedID ?? profiles.first?.id
        await selectionChanged()
    }

    // MARK: Profiles

    func selectionChanged() async {
        stop()
        guard let profile else { return }
        page.open(profile.address)
        let records = await store.records(profile.id)
        nextEpisode = (records.map(\.episode).max() ?? 0) + 1
        countRecords(records)
        network = await store.network(profile.id)
        gridNetwork = await store.network(profile.id, name: Self.gridNetworkName)
        observationNetworks = [:]
        for observation in profile.observations.map(PlayObservation.init) where observation.learned {
            let name = Self.observationNetworkName(observation)
            observationNetworks[name] = await store.network(profile.id, name: name)
        }
        gameHistory = await store.games(profile.id)
        trainingHistory = await store.trainings(profile.id)
        report = nil
        choices = []
        // The counts on screen belong to one game.
        steps = 0
        games = 0
        recentScores = []
        score = nil
        lastMilliseconds = nil
        status = ""
        await refreshNetworkState()
    }

    func save(_ edited: PlayProfile) async {
        let previous = profiles.first { $0.id == edited.id }
        if let index = profiles.firstIndex(where: { $0.id == edited.id }) {
            profiles[index] = edited
        } else {
            profiles.append(edited)
        }
        persistProfiles()
        if selectedID != edited.id || previous?.address != edited.address {
            selectedID = edited.id
            await selectionChanged()
        } else {
            await refreshNetworkState()
        }
    }

    func delete(_ id: UUID) async {
        guard profiles.count > 1 else { return }
        profiles.removeAll { $0.id == id }
        await store.erase(id)
        persistProfiles()
        if selectedID == id {
            selectedID = profiles.first?.id
            await selectionChanged()
        }
    }

    /// Deletes the records and the network of the current game, keeping its settings.
    func eraseLearning() async {
        guard let profile, mode == .idle else { return }
        await store.erase(profile.id)
        network = nil
        gridNetwork = nil
        observationNetworks = [:]
        report = nil
        gameHistory = []
        trainingHistory = []
        nextEpisode = 1
        countRecords([])
        await refreshNetworkState()
        status = "記録と学習結果を削除しました。"
    }

    private func persistProfiles() {
        let profiles = profiles
        Task { try? await store.saveProfiles(profiles) }
    }

    private func countRecords(_ records: [PlayRecord]) {
        humanRecords = records.filter { $0.source == .human }.count
        modelRecords = records.count - humanRecords
    }

    // MARK: Modes

    func stop() {
        loop?.cancel()
        loop = nil
        if mode == .recording || mode == .playing, let profile {
            Task { try? await store.save(profile.id) }
        }
        mode = .idle
        UIApplication.shared.isIdleTimerDisabled = appState?.serverRunning ?? false
    }

    func startPlaying() {
        guard mode == .idle, let profile else { return }
        if let problem = profile.problem { status = problem; return }
        mode = .playing
        UIApplication.shared.isIdleTimerDisabled = true
        loop = Task { [weak self] in await self?.play(profile) }
    }

    func startRecording() {
        guard mode == .idle, let profile else { return }
        if let problem = profile.problem { status = problem; return }
        mode = .recording
        UIApplication.shared.isIdleTimerDisabled = true
        status = "ゲームを操作してください。操作の直前の画面と操作が記録されます。"
        loop = Task { [weak self] in await self?.watch(profile) }
    }

    func pickAction() {
        guard mode == .idle else { return }
        mode = .pickingAction
        status = "ページ上で、追加したい操作（タップ・長押し・スワイプ）をしてください。"
    }

    /// Good or bad for what the model did just now: the last few actions share it, the latest the most.
    func judge(_ good: Bool) {
        guard let profile else { return }
        let episode = mode == .playing ? nextEpisode : nextEpisode - 1
        Task {
            await store.addReward(good ? 1 : -1, toLast: 3, episode: episode, in: profile.id)
            try? await store.save(profile.id)
        }
        status = good ? "直前の操作を「良い」と記録しました。" : "直前の操作を「悪い」と記録しました。"
    }

}

// MARK: - Model play

extension PlayController {
    private func play(_ profile: PlayProfile) async {
        let fast = profile.fastMode ? usableGridNetwork(profile) : nil
        let model: (id: String, image: Bool, decisions: Bool)
        if let loaded = await appState?.loadedDecisionModel(), fast != nil || loaded.image {
            model = loaded
        } else if fast != nil {
            model = (Self.gridNetworkName, false, false)
        } else {
            guard let usable = await usableModel() else { mode = .idle; return }
            model = usable
        }
        fastActive = fast != nil
        var game = GameTracker()
        // The gesture runs while the next screen is read; a new one waits for the last to end.
        var gesture: Task<Void, Never>?
        var previous: (record: PlayRecord, grid: [Float])?
        var lastScore = await readScore(profile)
        var generator = SystemRandomNumberGenerator()
        if profile.fastMode, fast == nil {
            status = "高速モードは学習のあとで使えます。今回はモデルで操作します。"
            try? await Task.sleep(for: .seconds(2))
        }
        let (engine, label) = await prepareNeuralEngine(profile, model: model.id, fast: fast != nil)
        let key = fast == nil ? featureKey(model: model.id, engine: engine, profile) : Self.gridNetworkName
        playing: while !Task.isCancelled, mode == .playing {
            let started = Date()
            game.lap("pause", at: started)
            guard let shot = await page.snapshot(width: CGFloat(profile.imageWidth)), let grid = PixelGrid.values(shot.image) else {
                try? await Task.sleep(for: .milliseconds(300))
                continue
            }
            lastShotMilliseconds = Date().timeIntervalSince(started) * 1000
            game.lap("shot")
            let newScore = await readScore(profile)
            game.lap("score")
            if var last = previous {
                last.record.reward += reward(after: last.record, profile, scores: (lastScore, newScore), grids: (last.grid, grid))
                try? await store.update(last.record, in: profile.id)
                previous = last
            }
            game.observe(score: newScore, previous: lastScore)
            lastScore = newScore ?? lastScore
            score = lastScore
            let stalled = game.stalled(after: profile.stallMilliseconds)
            if stalled { await dropAfterCrash(game, profile); previous = nil }
            game.lap("save")
            let over = await gameIsOver(stalled, profile, image: shot.jpeg, model: fast == nil || model.image ? model.id : nil)
            game.lap("over")
            if over {
                await endGame(game, last: previous?.record, gesture: gesture, profile, model: fast == nil ? label : nil, score: lastScore)
                (previous, game) = (nil, GameTracker())
                lastScore = await readScore(profile)
                continue
            }
            let choosing = Date()
            // Training after a game replaces the networks, and the next game uses the new ones.
            let currentFast = fast == nil ? nil : usableGridNetwork(profile) ?? fast
            let actionNetwork = profile.usesLearning
                ? network.flatMap { $0.featureKey == key && $0.actions == profile.actionIDs ? $0 : nil } : nil
            networkActive = actionNetwork != nil
            let prior: [Float], features: [Float], scores: [Double]
            switch await decide(profile, jpeg: shot.jpeg, grid: grid, Decider(model.id, engine, currentFast, actionNetwork)) {
            case let .chosen(chosenPrior, chosenFeatures, chosenScores):
                (prior, features, scores) = (chosenPrior, chosenFeatures, chosenScores)
            case .busy:
                try? await Task.sleep(for: .milliseconds(200))
                continue
            case .failed:
                break playing
            }
            guard !Task.isCancelled, mode == .playing else { break }
            lastChoiceMilliseconds = Date().timeIntervalSince(choosing) * 1000
            game.lapDecision(image: lastEncodeMilliseconds, text: lastDecodeMilliseconds)
            let probabilities = DecisionResult.softmax(scores)
            var chosen = probabilities.indices.max { probabilities[$0] < probabilities[$1] } ?? 0
            if Double.random(in: 0..<1, using: &generator) < profile.exploration {
                chosen = Int.random(in: profile.actions.indices, using: &generator)
            }
            let (policy, used) = Self.policy(profile, fast: currentFast, network: actionNetwork)
            choices = profile.actions.indices.map {
                Choice(id: profile.actions[$0].id, probability: probabilities[$0], chosen: $0 == chosen)
            }
            lastMilliseconds = Date().timeIntervalSince(started) * 1000
            let record = PlayRecord(
                id: UUID(), episode: nextEpisode, action: profile.actions[chosen].id, source: .model, time: Date(),
                featureKey: Self.recordKey(key, profile), prior: prior
            )
            try? await store.append(record, image: shot.jpeg, features: features, to: profile.id)
            previous = (record, grid)
            game.moved(record.id, at: record.time, policy: policy, trainedSamples: used?.trainedSamples)
            steps += 1
            modelRecords += 1
            game.lap("save")
            await gesture?.value
            game.lap("gesture")
            let move = profile.actions[chosen].gesture
            gesture = Task { await page.perform(move) }
            await pause(profile, since: started)
        }
        try? await store.save(profile.id)
        if mode == .playing { mode = .idle }
        if status.hasPrefix("プレイ中") { status = "停止しました。" }
    }

    /// Score gains are rewarded; an action other than waiting that changed nothing on the screen is a wasted move.
    private func reward(
        after record: PlayRecord, _ profile: PlayProfile, scores: (Double?, Double?), grids: ([Float], [Float])
    ) -> Double {
        var reward = 0.0
        if let before = scores.0, let after = scores.1, after != before {
            reward += after > before ? min(1, 0.5 + log10(after - before + 1) / 6) : -0.5
        }
        let gesture = profile.actions.first { $0.id == record.action }?.gesture
        if gesture != .wait, PixelGrid.change(grids.0, grids.1) < 0.002 { reward -= 0.3 }
        return reward
    }

    /// How a move was chosen, and the network that chose it.
    private static func policy(
        _ profile: PlayProfile, fast: PolicyNetwork?, network: PolicyNetwork?
    ) -> (GameResult.Policy, PolicyNetwork?) {
        if profile.exploration >= 1 { return (.random, nil) }
        if let fast { return (.fast, fast) }
        return network.map { (.corrected, $0) } ?? (.model, nil)
    }

    private enum Decision {
        case chosen(prior: [Float], features: [Float], scores: [Double])
        /// The model is answering someone else; try again.
        case busy
        case failed
    }

    /// Scores the actions for one screen: with the fast mode's network alone, or with the model and the learned correction.
    /// What makes a decision: the model (and the Neural Engine model that runs its language model, if any), or the fast
    /// network; and the network that corrects the model.
    private struct Decider {
        var model: String
        var engine: String?
        var fast: PolicyNetwork?
        var network: PolicyNetwork?

        init(_ model: String, _ engine: String?, _ fast: PolicyNetwork?, _ network: PolicyNetwork?) {
            (self.model, self.engine, self.fast, self.network) = (model, engine, fast, network)
        }
    }

    /// Asks the profile's observations of a screen, then the action question with the sentences they chose added to the
    /// situation. An observation is a choice between "yes" and "no", so the answer is a letter, which the Neural Engine
    /// models also read. With a `grid`, a `learned` observation whose network is trained is answered by the network.
    private func decideSeeing(
        _ profile: PlayProfile, jpeg: Data, grid: [Float]?, model: String, engine: String?, lastMove: String? = nil
    ) async throws -> Seen {
        let images = [ImageInput(data: jpeg, mimeType: "image/jpeg")]
        var seen = Seen(result: DecisionResult(scores: []), margins: [])
        var sentences: [String] = []
        for observation in profile.observations.map(PlayObservation.init) {
            if let grid, observation.learned,
               let network = observationNetworks[Self.observationNetworkName(observation)], network.inputSize == grid.count {
                let scores = network.scores(features: grid, prior: [0, 0])
                let margin = Float(scores[0] - scores[1])
                seen.margins.append(margin)
                sentences.append(margin > 0 ? observation.yes : observation.no)
                continue
            }
            var request = DecisionRequest(
                id: UUID().uuidString, model: model, state: profile.situation, images: images,
                question: DecisionQuestion(id: "observation", kind: .choice, instructions: observation.question, options: [
                    .init(key: "yes"), .init(key: "no")
                ]),
                wantsFeatures: false
            )
            request.neuralEngineModel = engine
            guard let result = try await appState?.decideOnDevice(request), result.scores.count == 2 else {
                throw InferenceError.backendUnavailable("The model did not answer an observation.")
            }
            let margin = Float(result.scores[0] - result.scores[1])
            seen.margins.append(margin)
            sentences.append(observation.sentence(for: margin))
            seen.encodeMilliseconds += result.encodeMilliseconds
            seen.decodeMilliseconds += result.decodeMilliseconds
        }
        if let lastMove, !lastMove.isEmpty { sentences.append("The last move was: \(lastMove).") }
        let situation = ([profile.situation] + sentences).filter { !$0.isEmpty }.joined(separator: " ")
        var request = DecisionRequest(
            id: UUID().uuidString, model: model, state: situation, images: images, question: question(profile),
            wantsFeatures: true
        )
        request.neuralEngineModel = engine
        guard let result = try await appState?.decideOnDevice(request) else { throw InferenceError.modelNotLoaded }
        seen.result = result
        seen.encodeMilliseconds += result.encodeMilliseconds
        seen.decodeMilliseconds += result.decodeMilliseconds
        return seen
    }

    /// The profile's Neural Engine model when it is loaded, so decisions run on it; nil otherwise.
    private func neuralEngineInUse(_ profile: PlayProfile) -> String? {
        #if arch(arm64)
        let name = profile.neuralEngineModel
        return !name.isEmpty && NeuralEngineLanguageModel.shared.loadedName == name ? name : nil
        #else
        return nil
        #endif
    }

    /// Loads the profile's Neural Engine model before the saved screens are read again, so the features match play.
    private func neuralEngineForTraining(_ profile: PlayProfile) async -> String? {
        #if arch(arm64)
        if !profile.neuralEngineModel.isEmpty {
            try? await NeuralEngineLanguageModel.shared.prepare(profile.neuralEngineModel)
        }
        #endif
        return neuralEngineInUse(profile)
    }

    /// Loads the profile's Core ML model on the Neural Engine and shows what plays. Returns the model's folder name
    /// (nil for llama.cpp alone, the fast mode, or a failed load) and the name the game history keeps.
    private func prepareNeuralEngine(_ profile: PlayProfile, model: String, fast: Bool) async -> (String?, String) {
        var engine: String?
        #if arch(arm64)
        let name = profile.neuralEngineModel
        if !fast, !name.isEmpty {
            status = "Neural Engine のモデル「\(name)」を準備しています（初回は端末上のコンパイルに数分かかります）…"
            do {
                try await NeuralEngineLanguageModel.shared.prepare(name)
                engine = name
            } catch {
                status = "Neural Engine のモデルを読み込めませんでした。llama.cpp で続けます: \(error.localizedDescription)"
                try? await Task.sleep(for: .seconds(2))
            }
        }
        #endif
        let label = engine == nil ? model : "\(model) + Neural Engine"
        status = fast ? "プレイ中（高速モード）" : "プレイ中（\(label)）"
        return (engine, label)
    }

    private func decide(_ profile: PlayProfile, jpeg: Data, grid: [Float], _ choice: Decider) async -> Decision {
        (lastEncodeMilliseconds, lastDecodeMilliseconds) = (0, 0)
        let (model, fast, network) = (choice.model, choice.fast, choice.network)
        if let fast {
            let silent = [Float](repeating: 0, count: profile.actions.count)
            return .chosen(prior: silent, features: grid, scores: fast.scores(features: grid, prior: silent))
        }
        let seen: Seen
        do {
            // The choice shown last is the previous move of this game (or, on its first screen, of the last one).
            let last = choices.first(where: \.chosen).flatMap { shown in profile.actions.first { $0.id == shown.id } }
            let move = profile.tellsLastMove ? last?.description : nil
            seen = try await decideSeeing(profile, jpeg: jpeg, grid: grid, model: model, engine: choice.engine, lastMove: move)
        } catch InferenceError.requestInProgress {
            return .busy
        } catch {
            status = "判断に失敗しました: \(error.localizedDescription)"
            return .failed
        }
        let result = seen.result
        guard result.scores.count == profile.actions.count else { return .failed }
        (lastEncodeMilliseconds, lastDecodeMilliseconds) = (seen.encodeMilliseconds, seen.decodeMilliseconds)
        let prior = result.scores.map(Float.init), features = result.features + seen.margins + grid
        return .chosen(prior: prior, features: features, scores: network?.scores(features: features, prior: prior) ?? result.scores)
    }

    /// A stalled score means a crash: what was done after it taught nothing, and the last move before it failed.
    private func dropAfterCrash(_ game: GameTracker, _ profile: PlayProfile) async {
        let crash = game.crash()
        await store.remove(crash.after, from: profile.id)
        modelRecords -= crash.after.count
        if let last = crash.last { await store.addReward(-1, to: last, in: profile.id) }
    }

    private func gameIsOver(_ stalled: Bool, _ profile: PlayProfile, image: Data, model: String?) async -> Bool {
        if stalled { return true }
        return await isOver(profile, image: image, model: model)
    }

    /// The last move before a game over failed; the game goes into the history, and the next one starts.
    private func endGame(
        _ game: GameTracker, last: PlayRecord?, gesture: Task<Void, Never>?, _ profile: PlayProfile, model: String?, score: Double?
    ) async {
        if var last {
            last.reward -= 1
            try? await store.update(last, in: profile.id)
        }
        if let result = game.result(score: score, model: model) { await recordGame(result, profile) }
        await gesture?.value
        await finishGame(profile, score: score)
    }

    private func recordGame(_ result: GameResult, _ profile: PlayProfile) async {
        try? await store.appendGame(result, to: profile.id)
        if self.profile?.id == profile.id { gameHistory.append(result) }
    }

    private func finishGame(_ profile: PlayProfile, score: Double?) async {
        games += 1
        if let score { recentScores = Array((recentScores + [score]).suffix(20)) }
        nextEpisode += 1
        try? await store.save(profile.id)
        // Saving drops the oldest records over the limit.
        countRecords(await store.records(profile.id))
        status = "ゲームオーバー（\(games) 回目）。次のゲームを始めます。"
        if profile.trainsAutomatically {
            mode = .training
            // In the fast mode, waiting for the model to read the new screens would stop the play for seconds.
            await train(profile, gridOnly: fastActive)
            guard !Task.isCancelled else { return }
            mode = .playing
        }
        if let restart = profile.restart {
            await page.perform(restart)
        } else {
            page.reload()
        }
        try? await Task.sleep(for: .milliseconds(1200))
    }

    private func pause(_ profile: PlayProfile, since started: Date) async {
        let remaining = Double(profile.intervalMilliseconds) / 1000 - Date().timeIntervalSince(started)
        try? await Task.sleep(for: .milliseconds(Int(max(remaining, 0.005) * 1000)))
    }

    private func readScore(_ profile: PlayProfile) async -> Double? {
        let value = await page.evaluate(profile.scoreScript)
        if let number = value as? Double { return number.isFinite ? number : nil }
        if let number = value as? Int { return Double(number) }
        guard let text = value as? String else { return nil }
        let digits = text.filter { $0.isNumber || $0 == "." || $0 == "-" }
        return Double(digits)
    }


    /// `model` is nil when no model that reads images is loaded; then only the script can tell.
    private func isOver(_ profile: PlayProfile, image: Data, model: String?) async -> Bool {
        if !profile.overScript.trimmingCharacters(in: .whitespaces).isEmpty {
            let value = await page.evaluate(profile.overScript)
            return (value as? Bool) ?? ((value as? Int).map { $0 != 0 } ?? false)
        }
        guard profile.judgeOverWithModel, let model else { return false }
        overChecks += 1
        guard overChecks % 5 == 0 else { return false }
        let question = DecisionQuestion.yesNo(
            id: "over", "Is the game over, so that a game-over, result or retry screen is shown instead of the game?"
        )
        let request = DecisionRequest(
            id: UUID().uuidString, model: model, state: profile.situation,
            images: [ImageInput(data: image, mimeType: "image/jpeg")], question: question
        )
        guard let result = try? await appState?.decideOnDevice(request) else { return false }
        return result.probabilities.first ?? 0 > 0.8
    }

}

// MARK: - Watching a person

extension PlayController {
    private func watch(_ profile: PlayProfile) async {
        var skipped = 0
        while !Task.isCancelled, mode == .recording {
            let started = Date()
            if let shot = await page.snapshot(width: CGFloat(profile.imageWidth)), let grid = PixelGrid.values(shot.image) {
                // A whole interval without input counts as choosing to wait, when the game has such an action.
                if let previous = latestShot, inputsSinceShot == 0, let wait = profile.waitIndex {
                    skipped += 1
                    if skipped % 2 == 0 { await saveDemonstration(previous, action: profile.actions[wait].id, profile) }
                }
                latestShot = Shot(jpeg: shot.jpeg, grid: grid)
                inputsSinceShot = 0
            }
            await pause(profile, since: started)
        }
    }

    private func touchBegan() {
        if mode == .recording { shotBeforeTouch = latestShot }
    }

    private func received(_ input: ObservedInput) {
        switch mode {
        case .pickingAction: addAction(from: input)
        case .recording:
            guard let profile else { return }
            inputsSinceShot += 1
            let shot: Shot?
            if case .key = input { shot = latestShot } else { shot = shotBeforeTouch ?? latestShot }
            shotBeforeTouch = nil
            guard let shot, let index = profile.action(matching: input) else {
                status = "どの操作にも当たらない入力でした（記録していません）。"
                return
            }
            Task { await saveDemonstration(shot, action: profile.actions[index].id, profile) }
            status = "記録: \(profile.actions[index].id)"
        default: break
        }
    }

    private func saveDemonstration(_ shot: Shot, action: String, _ profile: PlayProfile) async {
        let record = PlayRecord(id: UUID(), episode: nextEpisode, action: action, source: .human, time: Date())
        try? await store.append(record, image: shot.jpeg, features: [], to: profile.id)
        humanRecords += 1
    }

    private func addAction(from input: ObservedInput) {
        guard var profile else { return }
        mode = .idle
        let gesture: PlayGesture
        switch input {
        case let .key(name): gesture = .key(name)
        case let .touch(fromX, fromY, toX, toY, milliseconds):
            let round = { (value: Double) in (value * 100).rounded() / 100 }
            if hypot(toX - fromX, toY - fromY) > 0.06 {
                gesture = .swipe(fromX: round(fromX), fromY: round(fromY), toX: round(toX), toY: round(toY))
            } else if milliseconds > 500 {
                gesture = .hold(atX: round(fromX), atY: round(fromY), milliseconds: Int(milliseconds))
            } else {
                gesture = .tap(atX: round(fromX), atY: round(fromY))
            }
        }
        var number = profile.actions.count + 1
        while profile.actions.contains(where: { $0.id == "action\(number)" }) { number += 1 }
        profile.actions.append(PlayAction(id: "action\(number)", description: Self.describe(gesture), gesture: gesture))
        status = "操作「action\(number)」を追加しました。名前と説明は編集画面で変えられます。"
        Task { await save(profile) }
    }
}

// MARK: - Training

extension PlayController {
    func startTraining() {
        guard mode == .idle, let profile else { return }
        mode = .training
        loop = Task { [weak self] in
            await self?.train(profile)
            if self?.mode == .training { self?.mode = .idle }
        }
    }

    /// Reads every saved screen that the current model has not read yet, then trains the networks from scratch: the one that
    /// corrects the model, when a model that reads images is loaded, and the fast mode's, which needs no model.
    private func train(_ profile: PlayProfile, gridOnly: Bool = false) async {
        let loaded = await appState?.loadedDecisionModel().flatMap { $0.image ? $0 : nil }
        let model = gridOnly ? nil : loaded
        // With observations, the fast mode copies the model's choices; these are saved under this key.
        var teacher = profile.observations.isEmpty ? nil : loaded.map {
            featureKey(model: $0.id, engine: profile.neuralEngineModel.isEmpty ? nil : profile.neuralEngineModel, profile)
        } ?? ""
        var records = await store.records(profile.id).filter { record in profile.actions.contains { $0.id == record.action } }
        trainingProgress = 0
        defer { trainingProgress = nil }
        let weights = PlayReturns.weights(for: records)
        var messages: [String] = []
        if let model {
            let engine = await neuralEngineForTraining(profile)
            let key = featureKey(model: model.id, engine: engine, profile)
            guard await readMissing(&records, key: key, model: (model.id, engine), profile) else { return }
            if teacher != nil { teacher = key }
            var samples: [PolicySample] = []
            for (index, record) in records.enumerated() where weights[index] != 0 && record.featureKey == key {
                guard let action = profile.actions.firstIndex(where: { $0.id == record.action }),
                      let features = await store.features(record.id, profile.id) else { continue }
                samples.append(PolicySample(
                    features: features, prior: record.prior, action: action, weight: weights[index],
                    demonstration: record.source == .human
                ))
            }
            if samples.count >= 10 {
                status = "学習中（\(samples.count) 件）"
                guard let trained = await fit(samples, actions: profile.actionIDs, key: key, progress: 0.7...0.85) else {
                    status = "学習を中止しました。"
                    return
                }
                network = trained.network
                report = trained.report
                try? await store.saveNetwork(trained.network, profile.id)
                await recordTraining(TrainingRun(network: "network", report: trained.report), profile)
                messages.append("モデルの補正 \(samples.count) 件")
            }
        }
        if let teacher, !teacher.isEmpty, model != nil {
            guard await trainObservations(records, key: teacher, profile, messages: &messages) else { return }
        }
        let gridSamples = await gridSamples(records, weights: weights, teacher: teacher, profile)
        if gridSamples.count >= 10 {
            status = "高速モード用に学習中（\(gridSamples.count) 件）"
            let name = Self.gridNetworkName
            guard let trained = await fit(gridSamples, actions: profile.actionIDs, key: name, progress: 0.85...1) else {
                status = "学習を中止しました。"
                return
            }
            gridNetwork = trained.network
            try? await store.saveNetwork(trained.network, profile.id, name: name)
            await recordTraining(TrainingRun(network: name, report: trained.report), profile)
            let accuracy = trained.report.learnedAccuracy.map { "、一致率 \(Int($0 * 100))%" } ?? ""
            messages.append("高速モード \(gridSamples.count) 件\(accuracy)")
        }
        await refreshNetworkState()
        if messages.isEmpty {
            status = "学習に使える記録が足りません（10 件未満）。デモを記録するか、スコアやゲームオーバーを取れるようにしてください。"
        } else {
            status = "学習しました（" + messages.joined(separator: "・") + "）。"
                + (model == nil && !gridOnly ? "モデルが読み込まれていないため、モデルの補正は学習していません。" : "")
        }
    }

    private func recordTraining(_ run: TrainingRun, _ profile: PlayProfile) async {
        try? await store.appendTraining(run, to: profile.id)
        if self.profile?.id == profile.id { trainingHistory.append(run) }
    }

    /// Trains the networks of `learned` observations on the model's own answers (the margins saved under `key`), with the
    /// colour grid as input. False when training was stopped.
    private func trainObservations(
        _ records: [PlayRecord], key: String, _ profile: PlayProfile, messages: inout [String]
    ) async -> Bool {
        let observations = profile.observations.map(PlayObservation.init)
        for (index, observation) in observations.enumerated() where observation.learned {
            var samples: [PolicySample] = []
            for record in records where record.featureKey == key {
                guard let features = await store.features(record.id, profile.id),
                      features.count >= PixelGrid.count + observations.count else { continue }
                let margin = features[features.count - PixelGrid.count - observations.count + index]
                samples.append(PolicySample(
                    features: Array(features.suffix(PixelGrid.count)), prior: [0, 0],
                    action: margin > observation.threshold ? 0 : 1, weight: 1
                ))
            }
            guard samples.count >= 10 else { continue }
            let name = Self.observationNetworkName(observation)
            status = "観察「\(observation.question.prefix(30))…」を学習中（\(samples.count) 件）"
            guard let trained = await fit(samples, actions: ["yes", "no"], key: name, progress: 0.85...0.9) else {
                status = "学習を中止しました。"
                return false
            }
            observationNetworks[name] = trained.network
            try? await store.saveNetwork(trained.network, profile.id, name: name)
            await recordTraining(TrainingRun(network: name, report: trained.report), profile)
            let accuracy = trained.report.learnedAccuracy.map { "、一致率 \(Int($0 * 100))%" } ?? ""
            messages.append("観察 \(index + 1) \(samples.count) 件\(accuracy)")
        }
        return true
    }

    /// Examples for the fast mode's network, which reads only the colour grid that ends every saved feature file. Without
    /// observations it learns what was played, weighted by how it went. With them, the model told what they found is the
    /// better player, so the network copies the model's choice on every screen the model has read under `teacher`
    /// (a person's demonstrations still count as such), and new screens that the fast mode reaches are read and copied
    /// at the next full training.
    private func gridSamples(
        _ records: [PlayRecord], weights: [Float], teacher: String?, _ profile: PlayProfile
    ) async -> [PolicySample] {
        let silent = [Float](repeating: 0, count: profile.actions.count)
        var samples: [PolicySample] = []
        for (index, record) in records.enumerated() {
            let human = record.source == .human
            var action = profile.actions.firstIndex { $0.id == record.action }
            var weight = weights[index]
            if let teacher, !human {
                guard record.featureKey == teacher, record.prior.count == profile.actions.count else { continue }
                action = record.prior.indices.max { record.prior[$0] < record.prior[$1] }
                weight = 1
            }
            guard weight != 0, let action, let features = await store.features(record.id, profile.id),
                  features.count >= PixelGrid.count else { continue }
            samples.append(PolicySample(
                features: Array(features.suffix(PixelGrid.count)), prior: silent, action: action, weight: weight,
                demonstration: human
            ))
        }
        guard teacher != nil else { return samples }
        // The model mostly stays put: every choice gets the same total weight, so that the rare escapes are learnt too.
        var counts = [Float](repeating: 0, count: profile.actions.count)
        for sample in samples where !sample.demonstration { counts[sample.action] += 1 }
        let total = counts.reduce(0, +)
        return samples.map { sample in
            guard !sample.demonstration else { return sample }
            let balance = min(5, max(0.2, total / (Float(counts.count) * counts[sample.action])))
            return PolicySample(
                features: sample.features, prior: sample.prior, action: sample.action, weight: balance, demonstration: false
            )
        }
    }

    /// Lets the model read the saved screens it has not read; false when it stops answering or training is stopped.
    private func readMissing(
        _ records: inout [PlayRecord], key: String, model: (id: String, engine: String?), _ profile: PlayProfile
    ) async -> Bool {
        let missing = records.indices.filter { records[$0].featureKey != key }
        for (done, index) in missing.enumerated() {
            guard !Task.isCancelled else { return false }
            status = "記録した画面をモデルで読み直しています（\(done + 1)/\(missing.count)）"
            trainingProgress = Double(done) / Double(missing.count) * 0.7
            guard let jpeg = await store.image(records[index].id, profile.id), let grid = PixelGrid.values(jpeg: jpeg)?.values else {
                continue
            }
            guard let seen = await decideWhenFree({ try await self.decideSeeing(
                profile, jpeg: jpeg, grid: nil, model: model.id, engine: model.engine
            ) }) else {
                status = "モデルが応答しないため、学習を中止しました。"
                return false
            }
            records[index].featureKey = key
            records[index].prior = seen.result.scores.map(Float.init)
            try? await store.update(records[index], features: seen.result.features + seen.margins + grid, in: profile.id)
        }
        try? await store.save(profile.id)
        return true
    }

    /// Trains away from the main actor, showing the progress within `range`.
    private func fit(
        _ samples: [PolicySample], actions: [String], key: String, progress range: ClosedRange<Double>
    ) async -> (network: PolicyNetwork, report: PolicyTrainingReport)? {
        let progress = ProgressBox()
        let job = Task.detached(priority: .userInitiated) {
            let result = PolicyNetwork.train(samples: samples, actions: actions, featureKey: key) { value in
                progress.value = min(value, 0.99)
                return !Task.isCancelled
            }
            progress.value = 1
            return result
        }
        while progress.value < 1 {
            if Task.isCancelled { job.cancel() }
            trainingProgress = range.lowerBound + (range.upperBound - range.lowerBound) * progress.value
            try? await Task.sleep(for: .milliseconds(200))
        }
        return await job.value
    }

    /// Waits while the API or the chat holds the model.
    private func decideWhenFree<Answer>(_ ask: () async throws -> Answer?) async -> Answer? {
        for _ in 0..<100 {
            do {
                return try await ask()
            } catch InferenceError.requestInProgress {
                try? await Task.sleep(for: .milliseconds(300))
            } catch {
                return nil
            }
        }
        return nil
    }

    // MARK: Helpers

    private func usableModel() async -> (id: String, image: Bool, decisions: Bool)? {
        guard let model = await appState?.loadedDecisionModel() else {
            status = "モデルが読み込まれていません。右上の CPU ボタンかモデルタブで、画像を読めるモデル"
                + "（意思決定モデルの LiquidAI/d1-2B-GGUF など、または mmproj 付きの一般の画像モデル）を読み込んでください。"
            return nil
        }
        guard model.image else {
            status = "読み込まれているモデル（\(model.id)）は画像を読めません。mmproj（image projector）も入れてください。"
            return nil
        }
        return model
    }

    static let gridNetworkName = "grid"

    /// The fast mode's network when it was trained for the current actions.
    private func usableGridNetwork(_ profile: PlayProfile) -> PolicyNetwork? {
        gridNetwork.flatMap { $0.actions == profile.actionIDs && $0.inputSize == PixelGrid.count ? $0 : nil }
    }

    private func refreshNetworkState() async {
        let model = await appState?.loadedDecisionModel()
        modelName = model?.id
        guard let profile, let network, let model else {
            networkActive = false
            return
        }
        networkActive = profile.usesLearning
            && network.featureKey == featureKey(model: model.id, engine: neuralEngineInUse(profile), profile)
            && network.actions == profile.actionIDs
    }

    private func question(_ profile: PlayProfile) -> DecisionQuestion {
        DecisionQuestion(
            id: "action", kind: .choice, instructions: profile.question,
            options: profile.actions.map { .init(key: $0.id, description: $0.description.isEmpty ? nil : $0.description) }
        )
    }


    /// What the saved features depend on: the model and what runs it (llama.cpp, or a Core ML model on the Neural Engine,
    /// whose scores differ a little), what it was asked, and the picture format.
    private func featureKey(model: String, engine: String?, _ profile: PlayProfile) -> String {
        let model = engine.map { "\(model)+\($0)" } ?? model
        let text = [model, profile.situation, profile.question]
            + profile.actions.map { "\($0.id)=\($0.description)" }
            + profile.observations.map { "seen=" + PlayObservation($0).keyLine } + ["grid\(PixelGrid.columns)x\(PixelGrid.rows)", "v1"]
        var hash: UInt64 = 0xcbf29ce484222325
        for byte in text.joined(separator: "\u{1F}").utf8 {
            hash = (hash ^ UInt64(byte)) &* 0x100000001b3
        }
        return model + "#" + String(hash, radix: 16)
    }
}

/// Training progress, written by the training thread and read by the screen.
private final class ProgressBox: @unchecked Sendable {
    private let lock = NSLock()
    private var stored = 0.0

    var value: Double {
        get { lock.withLock { stored } }
        set { lock.withLock { stored = newValue } }
    }
}

// MARK: - Models

extension PlayController {
    /// Loads another installed model. The records and networks of each model are kept apart, so models can be compared.
    func switchModel(_ id: String) async {
        guard mode == .idle, let appState, id != modelName else { return }
        status = "\(id) を読み込んでいます…"
        await appState.loadModel(id)
        await refreshNetworkState()
        status = modelName == id ? "\(id) を読み込みました。" : "\(id) を読み込めませんでした。\(appState.lastError ?? "")"
    }

    /// Asks the model about the screen as it is now and shows its answer, without doing anything on the page.
    func tryOnce() {
        guard mode == .idle, let profile else { return }
        if let problem = profile.problem { status = problem; return }
        loop?.cancel()
        loop = Task { [weak self] in await self?.tryOnScreen(profile) }
    }

    private func tryOnScreen(_ profile: PlayProfile) async {
        guard let model = await usableModel() else { return }
        modelName = model.id
        guard let shot = await page.snapshot(width: CGFloat(profile.imageWidth)), let grid = PixelGrid.values(shot.image) else {
            status = "画面を撮影できませんでした。"
            return
        }
        let started = Date()
        let engine = neuralEngineInUse(profile)
        let result: DecisionResult, seen: [Float]
        do {
            let answer = try await decideSeeing(profile, jpeg: shot.jpeg, grid: grid, model: model.id, engine: engine)
            (result, seen) = (answer.result, answer.margins)
        } catch InferenceError.requestInProgress {
            status = "ほかの処理がモデルを使っています。少し待ってからもう一度試してください。"
            return
        } catch {
            status = "判断に失敗しました: \(error.localizedDescription)"
            return
        }
        guard !Task.isCancelled, result.scores.count == profile.actions.count else { return }
        let key = featureKey(model: model.id, engine: engine, profile)
        let corrector = network.flatMap { $0.featureKey == key && $0.actions == profile.actionIDs ? $0 : nil }
        let features = result.features + seen + grid
        let scores = corrector?.scores(features: features, prior: result.scores.map(Float.init)) ?? result.scores
        let probabilities = DecisionResult.softmax(scores)
        let chosen = probabilities.indices.max { probabilities[$0] < probabilities[$1] } ?? 0
        choices = profile.actions.indices.map {
            Choice(id: profile.actions[$0].id, probability: probabilities[$0], chosen: $0 == chosen)
        }
        lastMilliseconds = Date().timeIntervalSince(started) * 1000
        status = "この画面なら「\(profile.actions[chosen].id)」（\(Int(lastMilliseconds ?? 0)) ms"
            + (corrector == nil ? "、モデルのみ" : "、学習済みの補正あり") + "）。操作はしていません。"
    }
}
