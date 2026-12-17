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

    let page = PlayPage()
    private let store = ExperienceStore()
    private weak var appState: AppState?
    private var loop: Task<Void, Never>?
    private var network: PolicyNetwork?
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
        report = nil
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
        guard let model = await usableModel() else { mode = .idle; return }
        let key = featureKey(model: model.id, profile)
        let actionNetwork = network.flatMap { $0.featureKey == key && $0.actions == profile.actionIDs ? $0 : nil }
        networkActive = actionNetwork != nil
        var previous: (record: PlayRecord, grid: [Float])?
        var lastScore = await readScore(profile)
        var generator = SystemRandomNumberGenerator()
        status = "プレイ中（\(model.id)）"
        while !Task.isCancelled, mode == .playing {
            let started = Date()
            guard let shot = await page.snapshot(), let grid = PixelGrid.values(shot.image) else {
                try? await Task.sleep(for: .milliseconds(300))
                continue
            }
            let newScore = await readScore(profile)
            if var last = previous {
                last.record.reward += reward(after: last.record, profile, scores: (lastScore, newScore), grids: (last.grid, grid))
                try? await store.update(last.record, in: profile.id)
                previous = last
            }
            lastScore = newScore ?? lastScore
            score = lastScore
            if await isOver(profile, image: shot.jpeg, model: model.id) {
                if var last = previous?.record {
                    last.reward -= 1
                    try? await store.update(last, in: profile.id)
                }
                previous = nil
                await finishGame(profile, score: lastScore)
                lastScore = await readScore(profile)
                continue
            }
            let request = DecisionRequest(
                id: UUID().uuidString, model: model.id, state: profile.situation,
                images: [ImageInput(data: shot.jpeg, mimeType: "image/jpeg")], question: question(profile), wantsFeatures: true
            )
            let result: DecisionResult
            do {
                result = try await appState?.decideOnDevice(request) ?? DecisionResult(scores: [])
            } catch InferenceError.requestInProgress {
                try? await Task.sleep(for: .milliseconds(200))
                continue
            } catch {
                status = "判断に失敗しました: \(error.localizedDescription)"
                break
            }
            guard result.scores.count == profile.actions.count, !Task.isCancelled, mode == .playing else { break }
            let prior = result.scores.map(Float.init), features = result.features + grid
            let scores = actionNetwork?.scores(features: features, prior: prior) ?? result.scores
            let probabilities = DecisionResult.softmax(scores)
            var chosen = probabilities.indices.max { probabilities[$0] < probabilities[$1] } ?? 0
            if Double.random(in: 0..<1, using: &generator) < profile.exploration {
                chosen = Int.random(in: profile.actions.indices, using: &generator)
            }
            choices = profile.actions.indices.map {
                Choice(id: profile.actions[$0].id, probability: probabilities[$0], chosen: $0 == chosen)
            }
            lastMilliseconds = Date().timeIntervalSince(started) * 1000
            let record = PlayRecord(
                id: UUID(), episode: nextEpisode, action: profile.actions[chosen].id, source: .model, time: Date(),
                featureKey: key, prior: prior
            )
            try? await store.append(record, image: shot.jpeg, features: features, to: profile.id)
            previous = (record, grid)
            steps += 1
            modelRecords += 1
            await page.perform(profile.actions[chosen].gesture)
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

    private func finishGame(_ profile: PlayProfile, score: Double?) async {
        games += 1
        if let score { recentScores = Array((recentScores + [score]).suffix(20)) }
        nextEpisode += 1
        try? await store.save(profile.id)
        status = "ゲームオーバー（\(games) 回目）。次のゲームを始めます。"
        if profile.trainsAutomatically {
            mode = .training
            await train(profile)
            guard !Task.isCancelled else { return }
            mode = .playing
            let model = await usableModel()
            let key = model.map { featureKey(model: $0.id, profile) }
            networkActive = network.map { $0.featureKey == key && $0.actions == profile.actionIDs } ?? false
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
        try? await Task.sleep(for: .milliseconds(Int(max(remaining, 0.03) * 1000)))
    }

    private func readScore(_ profile: PlayProfile) async -> Double? {
        let value = await page.evaluate(profile.scoreScript)
        if let number = value as? Double { return number.isFinite ? number : nil }
        if let number = value as? Int { return Double(number) }
        guard let text = value as? String else { return nil }
        let digits = text.filter { $0.isNumber || $0 == "." || $0 == "-" }
        return Double(digits)
    }


    private func isOver(_ profile: PlayProfile, image: Data, model: String) async -> Bool {
        if !profile.overScript.trimmingCharacters(in: .whitespaces).isEmpty {
            let value = await page.evaluate(profile.overScript)
            return (value as? Bool) ?? ((value as? Int).map { $0 != 0 } ?? false)
        }
        guard profile.judgeOverWithModel else { return false }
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
            if let shot = await page.snapshot(), let grid = PixelGrid.values(shot.image) {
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

    static func describe(_ gesture: PlayGesture) -> String {
        let place = { (atX: Double, atY: Double) -> String in
            let column = atX < 0.34 ? "left" : (atX > 0.66 ? "right" : "center")
            let row = atY < 0.34 ? "top" : (atY > 0.66 ? "bottom" : "middle")
            return "the \(row) \(column) of the screen"
        }
        switch gesture {
        case .wait: return "do nothing"
        case let .tap(atX, atY): return "tap \(place(atX, atY))"
        case let .hold(atX, atY, _): return "press and hold \(place(atX, atY))"
        case let .swipe(fromX, fromY, toX, toY):
            let horizontal = abs(toX - fromX) > abs(toY - fromY)
            return "swipe " + (horizontal ? (toX > fromX ? "right" : "left") : (toY > fromY ? "down" : "up"))
        case let .key(name): return "press the \(name) key"
        }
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

    /// Reads every saved screen that the current model has not read yet, then trains the network from scratch.
    private func train(_ profile: PlayProfile) async {
        guard let model = await usableModel() else { return }
        let key = featureKey(model: model.id, profile)
        var records = await store.records(profile.id).filter { record in profile.actions.contains { $0.id == record.action } }
        let missing = records.indices.filter { records[$0].featureKey != key }
        trainingProgress = 0
        defer { trainingProgress = nil }
        for (done, index) in missing.enumerated() {
            guard !Task.isCancelled else { return }
            status = "記録した画面をモデルで読み直しています（\(done + 1)/\(missing.count)）"
            trainingProgress = Double(done) / Double(missing.count) * 0.7
            guard let jpeg = await store.image(records[index].id, profile.id), let grid = PixelGrid.values(jpeg: jpeg)?.values else {
                continue
            }
            let request = DecisionRequest(
                id: UUID().uuidString, model: model.id, state: profile.situation,
                images: [ImageInput(data: jpeg, mimeType: "image/jpeg")], question: question(profile), wantsFeatures: true
            )
            guard let result = await decideWhenFree(request) else {
                status = "モデルが応答しないため、学習を中止しました。"
                return
            }
            records[index].featureKey = key
            records[index].prior = result.scores.map(Float.init)
            try? await store.update(records[index], features: result.features + grid, in: profile.id)
        }
        try? await store.save(profile.id)
        let weights = PlayReturns.weights(for: records)
        var samples: [PolicySample] = []
        for (index, record) in records.enumerated() where weights[index] != 0 && record.featureKey == key {
            guard let action = profile.actions.firstIndex(where: { $0.id == record.action }),
                  let features = await store.features(record.id, profile.id) else { continue }
            samples.append(PolicySample(
                features: features, prior: record.prior, action: action, weight: weights[index],
                demonstration: record.source == .human
            ))
        }
        guard samples.count >= 10 else {
            status = "学習に使える記録が足りません（\(samples.count) 件）。デモを記録するか、スコアやゲームオーバーを取れるようにしてください。"
            return
        }
        status = "学習中（\(samples.count) 件）"
        let actions = profile.actionIDs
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
            trainingProgress = 0.7 + 0.3 * progress.value
            try? await Task.sleep(for: .milliseconds(200))
        }
        guard let trained = await job.value else {
            status = "学習を中止しました。"
            return
        }
        network = trained.network
        report = trained.report
        try? await store.saveNetwork(trained.network, profile.id)
        await refreshNetworkState()
        status = "学習しました（\(samples.count) 件）。"
    }

    /// Waits while the API or the chat holds the model.
    private func decideWhenFree(_ request: DecisionRequest) async -> DecisionResult? {
        for _ in 0..<100 {
            do {
                return try await appState?.decideOnDevice(request)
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
            status = "モデルが読み込まれていません。モデルタブで、画像を読める意思決定モデル（例: LiquidAI/d1-2B-GGUF と mmproj）を読み込んでください。"
            return nil
        }
        guard model.image else {
            status = "読み込まれているモデル（\(model.id)）は画像を読めません。mmproj（image projector）も入れてください。"
            return nil
        }
        return model
    }

    private func refreshNetworkState() async {
        guard let profile, let network, let model = await appState?.loadedDecisionModel() else {
            networkActive = false
            return
        }
        networkActive = network.featureKey == featureKey(model: model.id, profile) && network.actions == profile.actionIDs
    }

    private func question(_ profile: PlayProfile) -> DecisionQuestion {
        DecisionQuestion(
            id: "action", kind: .choice, instructions: profile.question,
            options: profile.actions.map { .init(key: $0.id, description: $0.description.isEmpty ? nil : $0.description) }
        )
    }

    /// What the saved features depend on: the model, what it was asked, and the picture format.
    private func featureKey(model: String, _ profile: PlayProfile) -> String {
        let text = [model, profile.situation, profile.question]
            + profile.actions.map { "\($0.id)=\($0.description)" } + ["grid\(PixelGrid.columns)x\(PixelGrid.rows)", "v1"]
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
