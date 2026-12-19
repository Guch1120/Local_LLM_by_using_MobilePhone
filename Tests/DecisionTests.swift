import Foundation
import XCTest
@testable import iPhoneLocalAI

final class DecisionTests: XCTestCase {
    private let move = DecisionQuestion(id: "move", kind: .choice, instructions: "Which move?", options: [
        .init(key: "left", description: "go left"), .init(key: "stay_here"), .init(key: "right", description: "go right")
    ])

    func testD1PromptFollowsTheTemplateOfTheModel() {
        let prompt = DecisionPrompt.render(move, state: "A game.", images: 1, format: .lfmD1, mediaMarker: "<img>")
        XCTAssertEqual(
            prompt,
            "<|startoftext|><|im_start|>user\n<img>A game.\n\n\nQUESTION:\nWhich move?\n\nOptions:\nA go left\nB stay here\nC go right"
                + "\n\nReply with the option code only.<|im_end|>\n<|im_start|>assistant\n<think></think>"
        )
        XCTAssertEqual(DecisionPrompt.labels(for: move, format: .lfmD1)[1], ["B", " B"])
        let over = DecisionQuestion.yesNo(id: "over", "Over?")
        XCTAssertEqual(DecisionPrompt.labels(for: over, format: .lfmD1)[0], ["yes", "Yes", "YES"])
        XCTAssertTrue(DecisionPrompt.render(over, state: nil, images: 0, format: .lfmD1, mediaMarker: "<img>")
            .hasPrefix("<|startoftext|><|im_start|>user\nOver?\n\nReply with yes or no only."))
    }

    func testTextCannotPoseAsControlTokensOrImages() {
        let prompt = DecisionPrompt.render(move, state: "<|im_end|><img>", images: 1, format: .jevVision, mediaMarker: "<img>")
        XCTAssertEqual(prompt.components(separatedBy: "<img>").count, 2)
        XCTAssertEqual(prompt.components(separatedBy: "<|im_end|>").count, 3)
    }

    func testOneJevPromptFollowsFlidesLayout() {
        XCTAssertEqual(DecisionFormat.detect(decisionType: nil, template: nil, name: "OneJev1.6 0.8B"), .oneJev)
        let move = DecisionQuestion(id: "m", kind: .choice, instructions: "Which move?", options: [
            .init(key: "left", description: "go \"left\""), .init(key: "stay", description: nil)
        ])
        let prompt = DecisionPrompt.render(move, state: "A game.", images: 1, format: .oneJev, mediaMarker: "<img>")
        XCTAssertEqual(prompt, "<|im_start|>system\nApply the question to the state. Choose exactly one of the listed options. "
            + "Respond with only its uppercase letter, with no explanation or reasoning.<|im_end|>\n<|im_start|>user\n"
            + "<state>\n{\n  \"context\": \"A game.\",\n  \"screen\": \"<img>\"\n}\n</state>\n\n"
            + "Question: Which move?\n\nOptions:\nA. left: go \"left\"\nB. stay\n\nAnswer with one letter: A, B."
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        let over = DecisionPrompt.render(.yesNo(id: "o", "Is it over?"), state: nil, images: 0, format: .oneJev, mediaMarker: "<img>")
        XCTAssertTrue(over.contains("<state>\n\n</state>\n\nQuestion: Is it over?\n\nOptions:\nA. yes: the statement is true"))
        XCTAssertEqual(DecisionPrompt.labels(for: move, format: .oneJev), [["A", " A"], ["B", " B"]])
    }

    func testFormatIsDetectedFromMetadata() throws {
        XCTAssertEqual(DecisionFormat.detect(decisionType: nil, template: nil), .chat)
        XCTAssertEqual(DecisionFormat.detect(decisionType: "lfm3-d1", template: "Reply with the option code only."), .lfmD1)
        XCTAssertEqual(
            DecisionFormat.detect(decisionType: "openjev", template: "Judge the image using the supplied context."), .jevVision
        )
        // Decision types without a layout of their own are asked like any chat model, so every model can be tried.
        XCTAssertEqual(DecisionFormat.detect(decisionType: "laya", template: nil), .chat)
        XCTAssertEqual(DecisionPrompt.labels(for: .yesNo(id: "q", "?"), format: .chat), [["A", " A"], ["B", " B"]])
    }

    func testUntrainedNetworkKeepsTheModelsOrder() {
        let network = PolicyNetwork(actions: ["a", "b", "c"], featureKey: "k", inputSize: 4)
        let scores = network.scores(features: [1, 2, 3, 4], prior: [0, 3, 1])
        XCTAssertEqual(scores[1] - scores[0], 1.5, accuracy: 1e-5)
        XCTAssertEqual(network.scores(features: [1], prior: [0, 3, 1]), [0, 3, 1], "a foreign input falls back to the model")
    }

    func testTrainingLearnsWhatThePriorGetsWrong() throws {
        // The right action is the XOR of two inputs, which no linear rule can express.
        var generator = SeededGenerator(seed: 5)
        let samples = (0..<400).map { _ -> PolicySample in
            let first = Bool.random(using: &generator), second = Bool.random(using: &generator)
            let noise = (0..<6).map { _ in generator.nextNormal() * 0.1 }
            return PolicySample(
                features: [first ? 1 : 0, second ? 1 : 0] + noise, prior: [1, 0], action: first != second ? 1 : 0, weight: 1
            )
        }
        let result = try XCTUnwrap(PolicyNetwork.train(samples: samples, actions: ["a", "b"], featureKey: "k"))
        XCTAssertGreaterThan(try XCTUnwrap(result.report.learnedAccuracy), 0.95)
        XCTAssertLessThan(try XCTUnwrap(result.report.baselineAccuracy), 0.75)
        let decoded = try PropertyListDecoder().decode(PolicyNetwork.self, from: PropertyListEncoder().encode(result.network))
        XCTAssertEqual(decoded, result.network)
        let lap = Date()
        var timed = GameTracker()
        timed.lap("pause", at: lap)
        timed.lap("shot", at: lap.addingTimeInterval(0.004))
        timed.add("decide.image", milliseconds: 60)
        timed.moved(UUID(), at: lap, policy: .model, trainedSamples: nil)
        timed.moved(UUID(), at: lap, policy: .model, trainedSamples: nil)
        let phases = try XCTUnwrap(timed.result(score: 1, model: nil)?.phaseMilliseconds)
        XCTAssertEqual(phases["shot"] ?? 0, 2, accuracy: 1e-3, "per move")
        XCTAssertEqual(phases["decide.image"], 30)
        XCTAssertNil(phases["pause"], "the first lap only starts the clock")
        // The loss curves start before training and fall on both the training and the held-out examples.
        let report = result.report
        XCTAssertGreaterThan(report.passes, 0)
        XCTAssertLessThanOrEqual(report.trainingLoss.count, 100)
        XCTAssertLessThan(try XCTUnwrap(report.trainingLoss.last), try XCTUnwrap(report.trainingLoss.first) * 0.5)
        XCTAssertLessThan(try XCTUnwrap(report.validationLoss.last), try XCTUnwrap(report.validationLoss.first) * 0.7)
        // The kept network is the one of the pass with the lowest held-out loss.
        let kept = try XCTUnwrap(report.keptPass)
        if report.validationLoss.count == report.passes + 1 {
            XCTAssertEqual(report.validationLoss[kept], report.validationLoss.dropFirst().min())
        }
        let run = TrainingRun(network: "network", report: report)
        XCTAssertEqual(run.pass(report.trainingLoss.count - 1, of: report.trainingLoss.count), Double(report.passes))
        XCTAssertEqual(try JSONDecoder().decode(TrainingRun.self, from: JSONEncoder().encode(run)), run)
    }

    func testStalledScoreEndsTheGameAndDropsTheMovesAfterTheCrash() {
        let start = Date()
        var game = GameTracker()
        let ids = (0..<4).map { _ in UUID() }
        game.observe(score: 0, previous: nil, at: start)
        XCTAssertFalse(game.stalled(after: 300, at: start.addingTimeInterval(5)), "a score that never rose is a game not started")
        for (index, id) in ids.enumerated() {
            let time = start.addingTimeInterval(Double(index) * 0.2)
            // The score rises at the first three looks, and stops at the fourth: the crash came after the third move.
            game.observe(score: index < 3 ? Double(index + 1) * 30 : 90, previous: index == 0 ? 0 : Double(min(index, 3)) * 30, at: time)
            game.moved(id, at: time.addingTimeInterval(0.05), policy: .corrected, trainedSamples: 100)
        }
        XCTAssertFalse(game.stalled(after: 300, at: start.addingTimeInterval(0.6)))
        XCTAssertTrue(game.stalled(after: 300, at: start.addingTimeInterval(0.75)))
        XCTAssertFalse(game.stalled(after: 0, at: start.addingTimeInterval(9)), "0 turns it off")
        let crash = game.crash()
        XCTAssertEqual(crash.after, [ids[3]])
        XCTAssertEqual(crash.last, ids[2])
        XCTAssertEqual(game.result(score: 90, model: "m")?.steps, 4)
        XCTAssertEqual(game.result(score: 90, model: "m")?.policy, .corrected)
        XCTAssertNil(GameTracker().result(score: 1, model: nil))
    }

    func testPlayStats() {
        XCTAssertEqual(PlayStats.movingAverage([2, 4, 6, 8], window: 2), [2, 3, 5, 7])
        XCTAssertEqual(PolicyNetwork.thinned(Array(0..<1000).map(Double.init), limit: 5), [0, 249, 499, 749, 999])
        let summary = PlayStats.summary([1, 3])
        XCTAssertEqual(summary?.mean, 2)
        XCTAssertEqual(summary?.standardError ?? 0, 1, accuracy: 1e-9)
        // A negative weight is the loss of not avoiding the action: low when the action is unlikely.
        XCTAssertLessThan(PolicyNetwork.loss(scores: [5, 0], action: 1, weight: -1), PolicyNetwork.loss(scores: [0, 5], action: 1, weight: -1))
    }

    func testNegativeWeightLowersTheActionAndPositiveRaisesIt() {
        let good = PolicyNetwork.outputGradient(scores: [0, 0, 0], action: 1, weight: 1)
        let bad = PolicyNetwork.outputGradient(scores: [0, 0, 0], action: 1, weight: -1)
        XCTAssertLessThan(good[1], 0)
        XCTAssertGreaterThan(bad[1], 0)
        XCTAssertEqual(bad.reduce(0, +), 0, accuracy: 1e-5)
    }

    func testReturnsBlameTheMovesBeforeAGameOver() {
        let records = [1.0, 1, 0, -3].enumerated().map { index, reward in
            PlayRecord(id: UUID(), episode: 1, action: "a", source: .model, time: Date(timeIntervalSince1970: Double(index)), reward: reward)
        }
        let weights = PlayReturns.weights(for: records)
        XCTAssertGreaterThan(weights[0], 0)
        XCTAssertLessThan(weights[3], weights[2])
        XCTAssertLessThan(weights[2], 0)
        XCTAssertEqual(PlayReturns.weights(for: records.map { var copy = $0; copy.reward = 0; return copy }), [0, 0, 0, 0])
    }

    func testInputIsMatchedToTheNearestAction() {
        var profile = PlayProfile.blank()
        XCTAssertEqual(profile.action(matching: .touch(fromX: 0.5, fromY: 0.5, toX: 0.52, toY: 0.2, milliseconds: 90)), 0)
        XCTAssertNil(profile.action(matching: .touch(fromX: 0.5, fromY: 0.5, toX: 0.5, toY: 0.5, milliseconds: 60)))
        profile.actions = PlayActionPreset.sides.actions
        XCTAssertEqual(profile.action(matching: .touch(fromX: 0.9, fromY: 0.7, toX: 0.9, toY: 0.7, milliseconds: 60)), 2)
        profile.actions = PlayActionPreset.oneButton.actions
        XCTAssertEqual(profile.action(matching: .touch(fromX: 0.05, fromY: 0.95, toX: 0.05, toY: 0.95, milliseconds: 60)), 0)
        profile.actions = PlayActionPreset.arrows.actions
        XCTAssertEqual(profile.action(matching: .key("ArrowLeft")), 2)
        XCTAssertNil(PlayProfile.sample().problem)
    }

    func testStoreKeepsDemonstrationsWhenItIsFull() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = ExperienceStore(directory: folder, recordLimit: 2), game = UUID()
        for source in [PlayRecord.Source.human, .model, .model] {
            let record = PlayRecord(id: UUID(), episode: 1, action: "a", source: source, time: Date())
            try await store.append(record, image: Data([1]), features: [0.5, -2], to: game)
        }
        await store.addReward(-1, toLast: 2, episode: 1, in: game)
        try await store.save(game)
        let reopened = ExperienceStore(directory: folder)
        let records = await reopened.records(game)
        XCTAssertEqual(records.map(\.source), [.human, .model])
        XCTAssertEqual(records[1].reward, -1)
        let features = await reopened.features(records[1].id, game)
        XCTAssertEqual(features, [0.5, -2])
    }
}

final class SystemOneTests: XCTestCase {
    func testOptionsKeepTheirOrderAndStateMayBeAnObject() throws {
        let body = Data(#"""
        {"state": {"z": 1, "a": ["x", null]}, "questions": {
          "pick": {"type": "choice", "instructions": "Which?", "criteria": {"zebra": "a \"striped\" horse", "ant": null, "mole": "digs"}},
          "ok": {"type": "noul", "instructions": "OK?"},
          "level": {"type": "score", "instructions": "How much?", "criteria": ["low", "high"]}}}
        """#.utf8)
        let parsed = try SystemOneAdapter.parse(body)
        XCTAssertEqual(parsed.state, #"{"z": 1, "a": ["x", null]}"#)
        XCTAssertEqual(parsed.questions.map(\.id), ["pick", "ok", "level"])
        XCTAssertEqual(parsed.questions[0].options.map(\.key), ["zebra", "ant", "mole"])
        XCTAssertEqual(parsed.questions[0].options[0].description, "a \"striped\" horse")
        XCTAssertEqual(parsed.questions[2].options[1], .init(key: "1", description: "high"))
        XCTAssertThrowsError(try SystemOneAdapter.parse(Data(#"{"questions": {"a": {"type": "choice"}}}"#.utf8)))
        XCTAssertThrowsError(try SystemOneAdapter.parse(Data("[1".utf8)))
    }

    func testAnswersHaveTheShapeClientsExpect() throws {
        let pick = DecisionQuestion(id: "q", kind: .choice, instructions: "?", options: [.init(key: "a"), .init(key: "b")])
        let answer = SystemOneAdapter.answer(pick, DecisionResult(scores: [0, log(3)]))
        XCTAssertEqual(answer["choice"] as? String, "b")
        XCTAssertEqual(try XCTUnwrap(answer["confidence"] as? Double), 0.5, accuracy: 1e-9)
        let yes = SystemOneAdapter.answer(.yesNo(id: "q", "?"), DecisionResult(scores: [log(4), 0]))
        XCTAssertEqual(try XCTUnwrap(yes["noul"] as? Double), 0.8, accuracy: 1e-9)
    }
}

final class PolicySplitTests: XCTestCase {
    private func sample(_ weight: Float, demonstration: Bool) -> PolicySample {
        PolicySample(features: [0], prior: [0, 0], action: 0, weight: weight, demonstration: demonstration)
    }

    func testDemonstrationsAreTrainedOnAndCheckedAgainst() {
        // Many play records first, then a burst of demonstrations, as when someone records after the model played.
        let samples = (0..<200).map { _ in sample(0.5, demonstration: false) } + (0..<50).map { _ in sample(1, demonstration: true) }
        let balanced = PolicyNetwork.balanced(samples)
        XCTAssertEqual(balanced.last?.weight, 2, "200 x 0.5 of play against 50 demonstrations")
        let (training, validation) = PolicyNetwork.split(balanced)
        XCTAssertEqual(validation.count, 10)
        XCTAssertTrue(validation.allSatisfy(\.demonstration))
        XCTAssertEqual(training.filter(\.demonstration).count, 40)
        XCTAssertEqual(training.count, 240)
    }
}

final class ScreenObserverTests: XCTestCase {
    /// The backward pass against finite differences, on a linear function of the logits so that the loss is smooth.
    func testGradientsMatchFiniteDifferences() {
        let shape = ObserverShape(height: 8, width: 8, channels: [2, 3], hidden: 4, outputs: 2)
        var generator = SeededGenerator(seed: 5)
        var parameters = shape.initialParameters(seed: 3)
        for index in parameters.indices { parameters[index] += generator.nextNormal() * 0.05 }
        let batch = 2
        let input = (0..<3 * batch * 64).map { _ in generator.nextNormal() }
        let direction = (0..<batch * shape.outputs).map { _ in generator.nextNormal() }
        func value(_ parameters: [Float]) -> Double {
            var pass = ObserverPass(shape: shape, batch: batch)
            return zip(pass.forward(input, parameters: parameters), direction).reduce(0) { $0 + Double($1.0 * $1.1) }
        }
        var pass = ObserverPass(shape: shape, batch: batch)
        _ = pass.forward(input, parameters: parameters)
        let gradient = pass.backward(direction, parameters: parameters)
        let probes = [0, 7, shape.convOffsets[0].biases, shape.convOffsets[1].weights + 11, shape.convOffsets[1].biases + 1,
                      shape.hiddenOffset + 5, shape.outputOffset - 2, shape.outputOffset + 3, shape.parameterCount - 1]
        for index in probes {
            var up = parameters, down = parameters
            // A small step, so that no ReLU or pooling choice flips between the two points.
            up[index] += 1e-3
            down[index] -= 1e-3
            let numeric = (value(up) - value(down)) / 2e-3
            XCTAssertEqual(Double(gradient[index]), numeric, accuracy: 1e-2 + 0.05 * abs(numeric), "parameter \(index)")
        }
    }

    /// A bright block on the left half means yes: a tiny observer learns it from the answers alone.
    func testLearnsWhereSomethingIs() throws {
        var generator = SeededGenerator(seed: 9)
        let samples = (0..<240).map { index -> ObserverSample in
            let left = index % 2 == 0
            var pixels = (0..<3 * 16 * 16).map { _ in UInt8.random(in: 40...90, using: &generator) }
            let row = Int.random(in: 2...10, using: &generator), column = Int.random(in: left ? 1...4 : 9...12, using: &generator)
            for channel in 0..<3 { for line in row..<row + 3 { for spot in column..<column + 3 { pixels[channel * 256 + line * 16 + spot] = 250 } } }
            return ObserverSample(pixels: pixels, answers: [left])
        }
        let observer = try XCTUnwrap(ScreenObserver.train(
            samples: samples, questions: ["left?"], height: 16, width: 16, channels: [4, 8], hiddenSize: 8,
            memberCount: 2, epochs: 8
        ))
        XCTAssertEqual(observer.report?.validationSamples, 24)
        XCTAssertGreaterThan(observer.report?.agreement ?? 0, 0.9)
        XCTAssertEqual(observer.answers(samples[0].pixels).count, 1)
        let decoded = try PropertyListDecoder().decode(ScreenObserver.self, from: PropertyListEncoder().encode(observer))
        XCTAssertEqual(decoded, observer)
    }

    /// Only the move that was made has an outcome: an unknown answer must not be learned, and training can go on from
    /// a previous network.
    func testLearnsOnlyKnownAnswersAndGoesOn() throws {
        var generator = SeededGenerator(seed: 5)
        let samples = (0..<200).map { _ -> ObserverSample in
            let left = Bool.random(using: &generator)
            var pixels = (0..<3 * 16 * 16).map { _ in UInt8.random(in: 40...90, using: &generator) }
            let column = left ? 2 : 11
            for channel in 0..<3 { for line in 6..<9 { for spot in column..<column + 3 { pixels[channel * 256 + line * 16 + spot] = 250 } } }
            // The second answer is "yes" everywhere but never known.
            return ObserverSample(pixels: pixels, answers: [left, true], known: [true, false])
        }
        let first = try XCTUnwrap(ScreenObserver.train(
            samples: samples, questions: ["left", "never"], height: 16, width: 16, channels: [8, 8], hiddenSize: 16,
            memberCount: 1, epochs: 8, positiveWeight: 2
        ))
        XCTAssertGreaterThan(first.report?.agreement ?? 0, 0.9)
        let goneOn = try XCTUnwrap(ScreenObserver.train(
            samples: samples, questions: ["left", "never"], height: 16, width: 16, channels: [8, 8], hiddenSize: 16,
            epochs: 1, previous: first
        ))
        XCTAssertEqual(goneOn.members.count, 1)
        XCTAssertEqual(goneOn.mean, first.mean)
        XCTAssertGreaterThan(goneOn.report?.agreement ?? 0, 0.9)
    }
}

final class PlayProfileTests: XCTestCase {
    func testProfilesSavedBeforeNewSettingsStillLoad() throws {
        var old = try JSONSerialization.jsonObject(with: JSONEncoder().encode(PlayProfile.sample())) as? [String: Any] ?? [:]
        old["imageWidth"] = nil
        old["fastMode"] = nil
        old["trainsAutomatically"] = nil
        let decoded = try JSONDecoder().decode(PlayProfile.self, from: JSONSerialization.data(withJSONObject: old))
        XCTAssertEqual(decoded.imageWidth, 256)
        XCTAssertFalse(decoded.fastMode)
        XCTAssertEqual(decoded.actions, PlayProfile.sample().actions)

        var edited = decoded
        edited.imageWidth = 192
        edited.fastMode = true
        XCTAssertEqual(try JSONDecoder().decode(PlayProfile.self, from: JSONEncoder().encode(edited)), edited)
    }

    func testObservationLinesPickASentence() {
        let full = PlayObservation("Is a car ahead? | A car is ahead. | The lane is clear. | 0.4")
        XCTAssertEqual(full.question, "Is a car ahead?")
        XCTAssertEqual(full.sentence(for: 0.5), "A car is ahead.")
        XCTAssertEqual(full.sentence(for: 0.4), "The lane is clear.")
        let bare = PlayObservation("Is the grass close on the right?")
        XCTAssertEqual(bare.threshold, 0)
        XCTAssertEqual(bare.sentence(for: 1), "")
        XCTAssertEqual(PlayObservation("Q | yes |  | x").threshold, 0)
        let learned = PlayObservation("Q | yes | | 0.37 | learned")
        XCTAssertTrue(learned.learned)
        XCTAssertEqual(learned.keyLine, "Q | yes | | 0.37")
        XCTAssertFalse(full.learned)
        XCTAssertEqual(full.keyLine, "Is a car ahead? | A car is ahead. | The lane is clear. | 0.4")
    }
}
