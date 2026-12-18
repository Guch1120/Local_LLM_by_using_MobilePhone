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

    /// The file name of the network that answers an observation.
    static func observationNetworkName(_ observation: PlayObservation) -> String {
        var hash: UInt64 = 0xcbf29ce484222325
        for byte in observation.question.utf8 { hash = (hash ^ UInt64(byte)) &* 0x100000001b3 }
        return "observation-" + String(hash, radix: 16)
    }

    /// The feature key a played screen is saved under. When networks may have answered some observations, the saved
    /// margins are not the model's, so the key is marked and the next training lets the model read the screen again:
    /// the networks learn only from the model's own answers.
    static func recordKey(_ key: String, _ profile: PlayProfile) -> String {
        profile.observations.contains { PlayObservation($0).learned } ? key + "~learned" : key
    }
}
