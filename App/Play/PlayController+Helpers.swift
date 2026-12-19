import CoreGraphics
import Foundation

/// Small pieces of the play controller: what a decision saw, and names derived from a game's settings.
extension PlayController {
    /// A decision on one screen, after the profile's observations of it.
    struct Seen {
        var result: DecisionResult
        /// For each observation, the yes score minus the no score (the model's, or a learned network's).
        var margins: [Float]
        /// Of all the model's passes, observations included.
        var encodeMilliseconds = 0.0
        var decodeMilliseconds = 0.0
    }

    /// A short English description of a gesture, as the model reads it among the options.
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

    /// The feature key a played screen is saved under. When networks may have answered some observations, the saved
    /// margins are not the model's, so the key is marked and the next training lets the model read the screen again:
    /// the networks learn only from the model's own answers.
    static func recordKey(_ key: String, _ profile: PlayProfile) -> String {
        profile.observations.contains { PlayObservation($0).learned } ? key + "~learned" : key
    }

    // MARK: Observer

    /// The questions of the `learned` observations, in order: the observer's outputs.
    static func learnedQuestions(_ profile: PlayProfile) -> [String] {
        profile.observations.map(PlayObservation.init).filter(\.learned).map(\.question)
    }

    /// The observer's answers for a screen, by question; nil when there is no observer for these observations.
    func observerAnswers(_ image: CGImage, _ profile: PlayProfile) -> [String: Float]? {
        guard let observer, observer.questions == Self.learnedQuestions(profile),
              let pixels = PixelGrid.planes(image, height: observer.height, width: observer.width) else { return nil }
        let answers = observer.answers(pixels)
        guard answers.count == observer.questions.count else { return nil }
        return Dictionary(zip(observer.questions, answers), uniquingKeysWith: { first, _ in first })
    }

    /// Screens saved under `key` (where the model itself answered the observations) with the model's answers to the
    /// `learned` ones: the observer's examples, oldest first.
    static func observerSamples(
        _ records: [PlayRecord], key: String, _ profile: PlayProfile, store: ExperienceStore
    ) async -> [ObserverSample] {
        let observations = profile.observations.map(PlayObservation.init)
        let learned = observations.indices.filter { observations[$0].learned }
        var samples: [ObserverSample] = []
        for record in records.sorted(by: { $0.time < $1.time }) where record.featureKey == key {
            guard let features = await store.features(record.id, profile.id),
                  features.count >= PixelGrid.count + observations.count,
                  let jpeg = await store.image(record.id, profile.id), let image = PixelGrid.values(jpeg: jpeg)?.image,
                  let pixels = PixelGrid.planes(image, height: ScreenObserver.defaultHeight, width: ScreenObserver.defaultWidth)
            else { continue }
            let margins = features[(features.count - PixelGrid.count - observations.count)...]
            let answers = learned.map { margins[margins.startIndex + $0] > observations[$0].threshold }
            samples.append(ObserverSample(pixels: pixels, answers: answers))
        }
        return samples
    }

    /// The observer's training as a line of the training history.
    static func trainingRun(_ report: ObserverTrainingReport, network: String = "observer") -> TrainingRun {
        TrainingRun(network: network, report: PolicyTrainingReport(
            samples: report.samples, validationSamples: report.validationSamples, baselineAccuracy: nil,
            learnedAccuracy: report.agreement, trainingLoss: report.trainingLoss, validationLoss: report.validationLoss,
            passes: report.trainingLoss.count
        ))
    }
}
