import Foundation

/// An input the app can give to a game page. Positions are fractions of the page's visible area (0...1).
enum PlayGesture: Codable, Sendable, Equatable {
    /// Do nothing this time.
    case wait
    case tap(atX: Double, atY: Double)
    case hold(atX: Double, atY: Double, milliseconds: Int)
    case swipe(fromX: Double, fromY: Double, toX: Double, toY: Double)
    /// A key by its DOM name, such as "ArrowLeft", "Enter" or " ".
    case key(String)
}

struct PlayAction: Codable, Sendable, Equatable, Identifiable {
    var id: String
    /// What the action does, in words the model can weigh.
    var description: String
    var gesture: PlayGesture
}

/// What a person did on the page while a demonstration was recorded.
enum ObservedInput: Sendable, Equatable {
    case touch(fromX: Double, fromY: Double, toX: Double, toY: Double, milliseconds: Double)
    case key(String)
}

/// Everything the app needs to play one game: the page, the question for the model, and the actions to choose from.
struct PlayProfile: Codable, Sendable, Equatable, Identifiable {
    var id: UUID
    var name: String
    /// A web address, or `sample:lane-dodge` for the page bundled with the app.
    var address: String
    /// Rules and goal of the game, given to the model as context.
    var situation: String
    var question: String
    var actions: [PlayAction]
    /// Pause between two decisions, counted from the start of the first. The model's own time comes first when it is longer.
    var intervalMilliseconds = 300
    /// JavaScript that returns the score as a number (digits are picked out of a text). Empty: no score.
    var scoreScript = ""
    /// JavaScript that returns true when the game is over. Empty: never, or judged by the model.
    var overScript = ""
    /// Ask the model "is the game over?" every few steps when there is no script for it.
    var judgeOverWithModel = false
    /// Game over as soon as a score that was rising has not changed for this long (0: off). For runners whose distance
    /// stops at a crash long before the result screen: the actions after the crash are dropped, and the penalty goes to
    /// the last one before it.
    var stallMilliseconds = 0
    /// How fast the page's clock runs, for tests (1: as usual). Below 1 the game's animation frames and
    /// `performance.now` are slowed, which slows games that move by elapsed time; the stall time stretches to match.
    var pageSpeed = 1.0
    /// Learn from game overs which move is risky on which screen (`ScreenObserver` with one output per action: "the game
    /// ended soon after this move"), and lower the model's score of risky moves. Learns after every game when training
    /// automatically. The random moves (`exploration`) are what shows it other moves.
    var learnsFromGameOver = false
    /// Input that starts the next round after a game over; nil reloads the page.
    var restart: PlayGesture?
    /// Share of random actions while playing, so that the app also learns about moves the model would not choose. 1 plays
    /// at random throughout: the baseline that learning has to beat.
    var exploration = 0.05
    /// Train after every game over, when there is something new to learn from.
    var trainsAutomatically = false
    /// Width in pixels of the screen picture the model reads. A narrower picture is fewer tokens: on the iPhone, 256 was as
    /// accurate as 360 on the sample game and took 146 instead of 241 ms; below 192 the projector's minimum applies.
    var imageWidth = 256
    /// Choose with the small network learned from the colour grid alone, without asking the model: a few milliseconds a step.
    var fastMode = false
    /// Correct the model with the network learned for this game. Off, the model plays alone (still recording), to compare.
    var usesLearning = true
    /// Folder name of a Core ML model in Application Support/CoreML that runs the language model on the Neural Engine
    /// (LiquidAI d1, scripts/coreml). Empty: llama.cpp on the GPU.
    var neuralEngineModel = ""
    /// Yes-or-no questions about the screen, asked before every decision, one `PlayObservation` line each. Decision models
    /// judge plain questions like "is a car ahead in the hamster's lane" well even when they cannot weigh them into a
    /// choice; told what they found, as sentences in the situation, they choose much better.
    var observations: [String] = []
    /// Adds the previous move to the situation ("The last move was: ..."), so that a move already under way on the
    /// screen is not undone by the next decision.
    var tellsLastMove = false

    static let imageWidths = [192, 256, 360]

    /// The action a person's input stands for, or nil when it matches none.
    func action(matching input: ObservedInput) -> Int? {
        switch input {
        case let .key(name):
            return actions.firstIndex { $0.gesture == .key(name) }
        case let .touch(fromX, fromY, toX, toY, _):
            let deltaX = toX - fromX, deltaY = toY - fromY
            let length = (deltaX * deltaX + deltaY * deltaY).squareRoot()
            return length > 0.06 ? swipeIndex(deltaX, deltaY, length) ?? nearestPoint(fromX, fromY) : nearestPoint(fromX, fromY)
        }
    }

    private func swipeIndex(_ deltaX: Double, _ deltaY: Double, _ length: Double) -> Int? {
        let matches = actions.indices.compactMap { index -> (index: Int, cosine: Double)? in
            guard case let .swipe(fromX, fromY, toX, toY) = actions[index].gesture else { return nil }
            let otherX = toX - fromX, otherY = toY - fromY
            let other = (otherX * otherX + otherY * otherY).squareRoot()
            guard other > 0 else { return nil }
            return (index, (deltaX * otherX + deltaY * otherY) / (length * other))
        }
        return matches.max { $0.cosine < $1.cosine }.flatMap { $0.cosine > 0.7 ? $0.index : nil }
    }

    private func nearestPoint(_ pointX: Double, _ pointY: Double) -> Int? {
        let matches = actions.indices.compactMap { index -> (index: Int, distance: Double)? in
            switch actions[index].gesture {
            case let .tap(atX, atY), let .hold(atX, atY, _):
                return (index, ((atX - pointX) * (atX - pointX) + (atY - pointY) * (atY - pointY)).squareRoot())
            default: return nil
            }
        }
        guard let best = matches.min(by: { $0.distance < $1.distance }) else { return nil }
        // With a single tap action the whole screen means that action, as in one-button games.
        return matches.count == 1 || best.distance < 0.3 ? best.index : nil
    }

    var waitIndex: Int? { actions.firstIndex { $0.gesture == .wait } }

    /// Problems that would make playing pointless, in words for the screen; nil when the profile can be used.
    var problem: String? {
        if actions.count < 2 { return "操作を 2 つ以上登録してください。" }
        if actions.count > DecisionPrompt.maximumOptions { return "操作は \(DecisionPrompt.maximumOptions) 個までです。" }
        if Set(actions.map(\.id)).count != actions.count { return "操作の名前が重複しています。" }
        if actions.contains(where: { $0.id.trimmingCharacters(in: .whitespaces).isEmpty }) { return "名前のない操作があります。" }
        return nil
    }

    /// Actions and question are part of what the learned network depends on.
    var actionIDs: [String] { actions.map(\.id) }
}

/// Ready-made sets of actions to start a profile from.
enum PlayActionPreset: String, CaseIterable, Identifiable {
    case swipes, arrows, sides, drag, oneButton, grid

    var id: String { rawValue }

    var title: String {
        switch self {
        case .swipes: return "上下左右にスワイプ（2048 など）"
        case .arrows: return "矢印キー"
        case .sides: return "画面の左・右をタップ"
        case .drag: return "左右に少しドラッグ（車線を移動するゲームなど）"
        case .oneButton: return "タップするか待つか"
        case .grid: return "画面を 3×3 に分けてタップ"
        }
    }

    var actions: [PlayAction] {
        switch self {
        case .swipes:
            return [
                PlayAction(id: "up", description: "swipe up", gesture: .swipe(fromX: 0.5, fromY: 0.65, toX: 0.5, toY: 0.35)),
                PlayAction(id: "down", description: "swipe down", gesture: .swipe(fromX: 0.5, fromY: 0.35, toX: 0.5, toY: 0.65)),
                PlayAction(id: "left", description: "swipe left", gesture: .swipe(fromX: 0.75, fromY: 0.5, toX: 0.25, toY: 0.5)),
                PlayAction(id: "right", description: "swipe right", gesture: .swipe(fromX: 0.25, fromY: 0.5, toX: 0.75, toY: 0.5))
            ]
        case .arrows:
            return ["Up", "Down", "Left", "Right"].map {
                PlayAction(id: $0.lowercased(), description: "press the \($0.lowercased()) arrow key", gesture: .key("Arrow\($0)"))
            }
        case .sides:
            return [
                PlayAction(id: "left", description: "tap the left side", gesture: .tap(atX: 0.17, atY: 0.6)),
                PlayAction(id: "stay", description: "do nothing", gesture: .wait),
                PlayAction(id: "right", description: "tap the right side", gesture: .tap(atX: 0.83, atY: 0.6))
            ]
        case .drag:
            // 0.155 of a 402-point-wide view is about 62 points: one lane in games steered by dragging, such as 走り屋ハム.
            // "stay" touches without moving, which also starts games that wait for the first touch.
            return [
                PlayAction(
                    id: "left", description: "move one lane to the left", gesture: .swipe(fromX: 0.5, fromY: 0.7, toX: 0.345, toY: 0.7)
                ),
                PlayAction(id: "stay", description: "stay in the current lane", gesture: .tap(atX: 0.5, atY: 0.7)),
                PlayAction(
                    id: "right", description: "move one lane to the right", gesture: .swipe(fromX: 0.5, fromY: 0.7, toX: 0.655, toY: 0.7)
                )
            ]
        case .oneButton:
            return [
                PlayAction(id: "tap", description: "tap the screen now", gesture: .tap(atX: 0.5, atY: 0.5)),
                PlayAction(id: "wait", description: "wait, do not tap yet", gesture: .wait)
            ]
        case .grid:
            let rows = ["top", "middle", "bottom"], columns = ["left", "center", "right"]
            return rows.indices.flatMap { row in
                columns.indices.map { column in
                    PlayAction(
                        id: "\(rows[row])_\(columns[column])", description: "tap the \(rows[row]) \(columns[column]) of the screen",
                        gesture: .tap(atX: (Double(column) + 0.5) / 3, atY: (Double(row) + 0.5) / 3)
                    )
                }
            }
        }
    }
}

extension PlayProfile {
    static let sampleAddress = "sample:lane-dodge"

    static func sample() -> PlayProfile {
        PlayProfile(
            id: UUID(uuidString: "5A3B1E00-0000-4000-8000-000000000001") ?? UUID(),
            name: "レーン回避（サンプル）",
            address: sampleAddress,
            situation: "A lane-dodging game. The player is the blue circle at the bottom.",
            question: "Which move avoids the red blocks?",
            actions: [
                PlayAction(id: "left", description: "move one lane to the left", gesture: .tap(atX: 0.17, atY: 0.5)),
                PlayAction(id: "stay", description: "stay in the current lane", gesture: .tap(atX: 0.5, atY: 0.5)),
                PlayAction(id: "right", description: "move one lane to the right", gesture: .tap(atX: 0.83, atY: 0.5))
            ],
            intervalMilliseconds: 100,
            scoreScript: "window.localAIGame.score",
            overScript: "window.localAIGame.over",
            restart: .tap(atX: 0.5, atY: 0.5)
        )
    }

    static func blank() -> PlayProfile {
        PlayProfile(
            id: UUID(), name: "新しいゲーム", address: "https://", situation: "This is a screenshot of a game.",
            question: "What should the player do next?", actions: PlayActionPreset.swipes.actions
        )
    }
}

extension PlayProfile {
    /// Settings added later are optional in saved profiles.
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(UUID.self, forKey: .id)
        name = try container.decode(String.self, forKey: .name)
        address = try container.decode(String.self, forKey: .address)
        situation = try container.decode(String.self, forKey: .situation)
        question = try container.decode(String.self, forKey: .question)
        actions = try container.decode([PlayAction].self, forKey: .actions)
        intervalMilliseconds = try container.decodeIfPresent(Int.self, forKey: .intervalMilliseconds) ?? 300
        scoreScript = try container.decodeIfPresent(String.self, forKey: .scoreScript) ?? ""
        overScript = try container.decodeIfPresent(String.self, forKey: .overScript) ?? ""
        judgeOverWithModel = try container.decodeIfPresent(Bool.self, forKey: .judgeOverWithModel) ?? false
        stallMilliseconds = try container.decodeIfPresent(Int.self, forKey: .stallMilliseconds) ?? 0
        restart = try container.decodeIfPresent(PlayGesture.self, forKey: .restart)
        exploration = try container.decodeIfPresent(Double.self, forKey: .exploration) ?? 0.05
        trainsAutomatically = try container.decodeIfPresent(Bool.self, forKey: .trainsAutomatically) ?? false
        imageWidth = try container.decodeIfPresent(Int.self, forKey: .imageWidth) ?? 256
        fastMode = try container.decodeIfPresent(Bool.self, forKey: .fastMode) ?? false
        usesLearning = try container.decodeIfPresent(Bool.self, forKey: .usesLearning) ?? true
        neuralEngineModel = try container.decodeIfPresent(String.self, forKey: .neuralEngineModel) ?? ""
        observations = try container.decodeIfPresent([String].self, forKey: .observations) ?? []
        tellsLastMove = try container.decodeIfPresent(Bool.self, forKey: .tellsLastMove) ?? false
        pageSpeed = min(1, max(0.1, try container.decodeIfPresent(Double.self, forKey: .pageSpeed) ?? 1))
        learnsFromGameOver = try container.decodeIfPresent(Bool.self, forKey: .learnsFromGameOver) ?? false
    }
}

/// One observation of a game: `question | sentence when yes | sentence when no | threshold | learned`. Everything after
/// the question may be left out. The model's yes score minus its no score is compared with the threshold (0 when left
/// out) to pick the sentence, which joins the situation of the action question; the difference itself is a feature of
/// the learned correction. Models lean towards yes or no differently for each question, hence the threshold.
/// `learned` lets the observer (a small convolutional network on the screen, `ScreenObserver`) answer during play instead
/// of the model, once training has taught it the model's answers on the saved screens: each such observation saves a
/// model pass, and the observer's answer (log-odds of yes) is compared with 0.
struct PlayObservation: Equatable, Sendable {
    let question: String
    let yes: String
    let no: String
    let threshold: Float
    let learned: Bool
    /// The line without the `learned` field: whether a network answers does not change what the model was asked.
    let keyLine: String

    init(_ line: String) {
        let parts = line.split(separator: "|", omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespaces) }
        question = parts[0]
        yes = parts.count > 1 ? parts[1] : ""
        no = parts.count > 2 ? parts[2] : ""
        threshold = parts.count > 3 ? Float(parts[3]) ?? 0 : 0
        learned = parts.count > 4 && parts[4].lowercased() == "learned"
        if parts.count > 4, let bar = line.lastIndex(of: "|") {
            keyLine = String(line[..<bar]).trimmingCharacters(in: .whitespaces)
        } else {
            keyLine = line
        }
    }

    /// The sentence for a yes-minus-no score; empty when there is none for that side.
    func sentence(for margin: Float) -> String {
        margin > threshold ? yes : no
    }
}
