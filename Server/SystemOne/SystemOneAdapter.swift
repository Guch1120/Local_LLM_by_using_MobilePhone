import Foundation

/// `POST /v1/systemone`: the typed-question API of TypeSafe Jev, as llama.cpp's server also offers it, so that clients
/// written for either (freefall's `jev` decider among them) can use the model on the phone.
enum SystemOneAdapter {
    struct Parsed {
        let model: String?
        let state: String?
        let images: [ImageInput]
        let questions: [DecisionQuestion]
    }

    static let maximumQuestions = 16
    static let maximumImages = 4

    static func parse(_ body: Data) throws -> Parsed {
        guard let text = String(data: body, encoding: .utf8), let root = OrderedJSON.parse(text), case .object = root else {
            throw RequestValidationError.invalid("The request body must be a JSON object.")
        }
        guard case let .object(entries)? = root["questions"], !entries.isEmpty, entries.count <= maximumQuestions else {
            throw RequestValidationError.invalid("\"questions\" must be an object with 1 to \(maximumQuestions) questions.")
        }
        var state = root["state"]
        var images = try imageURLs(root["files"]) + imageURLs(root["images"]) + assetImages(root["assets"])
        if case let .array(parts)? = state {
            // Image parts inside the state are taken out of the text, as the hosted decision APIs do.
            images += try parts.compactMap(\.imagePart).map(OpenAIRequestAdapter.decodeImageDataURL)
            let rest = parts.filter { $0.imagePart == nil }
            state = rest.count == 1 ? rest[0] : .array(rest)
        }
        guard images.count <= maximumImages else {
            throw RequestValidationError.invalid("At most \(maximumImages) images are supported.")
        }
        return Parsed(
            model: root["model"]?.string, state: state.flatMap { $0.isNull ? nil : $0.promptText }, images: images,
            questions: try entries.map { try question(id: $0.key, $0.value) }
        )
    }

    private static func question(id: String, _ value: OrderedJSON) throws -> DecisionQuestion {
        guard let type = value["type"]?.string, let kind = DecisionQuestion.Kind(rawValue: type) else {
            throw RequestValidationError.invalid("Question '\(id)' needs a \"type\" of choice, noul or score.")
        }
        guard let instructions = value["instructions"]?.promptText, !instructions.isEmpty else {
            throw RequestValidationError.invalid("Question '\(id)' needs \"instructions\".")
        }
        let criteria = value["criteria"]
        let options: [DecisionQuestion.Option]
        switch (kind, criteria) {
        case let (.choice, .object(entries)?):
            options = entries.map { .init(key: $0.key, description: $0.value.isNull ? nil : $0.value.promptText) }
        case let (.score, .array(levels)?):
            options = levels.enumerated().map { .init(key: String($0.offset), description: $0.element.promptText) }
        case (.noul, _):
            options = ["true", "false"].map { .init(key: $0, description: criteria?[$0]?.string) }
        default:
            throw RequestValidationError.invalid("Question '\(id)' needs \"criteria\": an object for choice, an array for score.")
        }
        let question = DecisionQuestion(id: id, kind: kind, instructions: instructions, options: options)
        do { try DecisionPrompt.validate(question) } catch { throw RequestValidationError.invalid(error.localizedDescription) }
        return question
    }

    static func answer(_ question: DecisionQuestion, _ result: DecisionResult) -> [String: Any] {
        let probabilities = result.probabilities
        if question.kind == .noul { return ["type": "noul", "noul": probabilities[0]] }
        let table = Dictionary(zip(question.options.map(\.key), probabilities)) { first, _ in first }
        if question.kind == .score {
            return [
                "type": "score", "score": probabilities.enumerated().reduce(0) { $0 + Double($1.offset) * $1.element },
                "legend": Dictionary(question.options.map { ($0.key, $0.description ?? $0.key) }) { first, _ in first },
                "probabilities": table
            ]
        }
        let best = probabilities.indices.max { probabilities[$0] < probabilities[$1] } ?? 0
        let chance = 1 / Double(probabilities.count)
        return [
            "type": "choice", "choice": question.options[best].key, "probabilities": table,
            "confidence": max(0, (probabilities[best] - chance) / (1 - chance))
        ]
    }

    private static func imageURLs(_ value: OrderedJSON?) throws -> [ImageInput] {
        guard case let .array(items)? = value else { return [] }
        return try items.map { item in
            guard let url = item.string else { throw RequestValidationError.invalid("Images must be data URLs.") }
            return try OpenAIRequestAdapter.decodeImageDataURL(url)
        }
    }

    /// TypeSafe's `assets`: an object of `{"type": "image", "format": "jpg", "data_base64": "..."}`.
    private static func assetImages(_ value: OrderedJSON?) throws -> [ImageInput] {
        guard case let .object(entries)? = value else { return [] }
        return try entries.map(\.value).filter { $0["type"]?.string == "image" }.map { asset in
            let format = asset["format"]?.string?.lowercased() == "png" ? "png" : "jpeg"
            return try OpenAIRequestAdapter.decodeImageDataURL("data:image/\(format);base64,\(asset["data_base64"]?.string ?? "")")
        }
    }
}

extension HTTPServer {
    func handleSystemOne(_ body: Data, on session: any HTTPResponseSink) async {
        let parsed: SystemOneAdapter.Parsed
        do {
            parsed = try SystemOneAdapter.parse(body)
        } catch {
            await sendError(type: "invalid_request", message: error.localizedDescription, requestID: nil, status: 400, on: session)
            return
        }
        let requestID = UUID().uuidString
        let active = await inference.activeModel().id
        // Clients written for the hosted API send its model names; only an installed model's ID switches models here.
        var model = active ?? ""
        if let wanted = parsed.model, wanted != active, let modelLoader, await modelLoader(wanted) { model = wanted }
        do {
            var answers: [String: Any] = [:]
            var promptTokens = 0
            for question in parsed.questions {
                let result = try await inference.decide(DecisionRequest(
                    id: requestID, model: model, state: parsed.state, images: parsed.images, question: question
                ))
                answers[question.id] = SystemOneAdapter.answer(question, result)
                promptTokens += result.promptTokens
            }
            await session.sendJSON([
                "model": model, "answers": answers, "usage": ["input_tokens": promptTokens, "output_tokens": 0]
            ], status: 200)
        } catch {
            let mapped = map(error)
            await sendError(type: mapped.type, message: mapped.message, requestID: requestID, status: mapped.status, on: session)
        }
    }
}

/// JSON that keeps the order of object keys, which `JSONSerialization` loses. The order of the options is part of a
/// question: it decides which letter stands for which option.
indirect enum OrderedJSON {
    struct Entry {
        let key: String
        let value: OrderedJSON
    }

    case object([Entry])
    case array([OrderedJSON])
    case string(String)
    /// Numbers, booleans and null, as written.
    case literal(String)

    subscript(_ key: String) -> OrderedJSON? {
        guard case let .object(entries) = self else { return nil }
        return entries.last { $0.key == key }?.value
    }

    var string: String? {
        if case let .string(value) = self { return value }
        return nil
    }

    var isNull: Bool {
        if case .literal("null") = self { return true }
        return false
    }

    /// The data URL of an `{"type": "image_url", "image_url": {"url": ...}}` part.
    var imagePart: String? {
        guard self["type"]?.string == "image_url" else { return nil }
        return self["image_url"]?["url"]?.string ?? self["image_url"]?.string ?? ""
    }

    /// A string as it is, anything else as JSON.
    var promptText: String { string ?? json }

    private var json: String {
        switch self {
        case let .object(entries): return "{" + entries.map { Self.quoted($0.key) + ": " + $0.value.json }.joined(separator: ", ") + "}"
        case let .array(items): return "[" + items.map(\.json).joined(separator: ", ") + "]"
        case let .string(value): return Self.quoted(value)
        case let .literal(value): return value
        }
    }

    private static func quoted(_ text: String) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .withoutEscapingSlashes
        return (try? encoder.encode(text)).flatMap { String(data: $0, encoding: .utf8) } ?? "\"\""
    }

    static func parse(_ text: String) -> OrderedJSON? {
        // JSONSerialization checks the syntax; the reader below only has to find the structure.
        guard (try? JSONSerialization.jsonObject(with: Data(text.utf8))) != nil else { return nil }
        var reader = Reader(bytes: Array(text.utf8))
        return reader.value()
    }

    private struct Reader {
        let bytes: [UInt8]
        var position = 0

        mutating func value() -> OrderedJSON? {
            skipSeparators()
            guard position < bytes.count else { return nil }
            switch bytes[position] {
            case UInt8(ascii: "{"):
                position += 1
                var entries: [Entry] = []
                while !closes(UInt8(ascii: "}")) {
                    guard let key = text(), let value = value() else { return nil }
                    entries.append(Entry(key: key, value: value))
                }
                return .object(entries)
            case UInt8(ascii: "["):
                position += 1
                var items: [OrderedJSON] = []
                while !closes(UInt8(ascii: "]")) {
                    guard let item = value() else { return nil }
                    items.append(item)
                }
                return .array(items)
            case UInt8(ascii: "\""): return text().map { .string($0) }
            default:
                let start = position
                while position < bytes.count, !Self.ends.contains(bytes[position]) { position += 1 }
                return start == position ? nil : .literal(String(bytes: bytes[start..<position], encoding: .utf8) ?? "null")
            }
        }

        private static let separators = Set(" \t\r\n,:".utf8)
        private static let ends = Set(" \t\r\n,:]}".utf8)

        private mutating func skipSeparators() {
            while position < bytes.count, Self.separators.contains(bytes[position]) { position += 1 }
        }

        private mutating func closes(_ end: UInt8) -> Bool {
            skipSeparators()
            guard position < bytes.count else { return true }
            guard bytes[position] == end else { return false }
            position += 1
            return true
        }

        private mutating func text() -> String? {
            let start = position
            position += 1
            while position < bytes.count, bytes[position] != UInt8(ascii: "\"") {
                position += bytes[position] == UInt8(ascii: "\\") ? 2 : 1
            }
            position += 1
            guard position <= bytes.count else { return nil }
            return try? JSONDecoder().decode(String.self, from: Data(bytes[start..<position]))
        }
    }
}
