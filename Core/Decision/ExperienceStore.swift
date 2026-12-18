import Foundation

/// One remembered moment of a game: the screen (a JPEG next to this record), the action taken, and what came of it.
struct PlayRecord: Codable, Sendable, Identifiable, Equatable {
    enum Source: String, Codable, Sendable {
        case human
        case model
    }

    let id: UUID
    let episode: Int
    let action: String
    let source: Source
    let time: Date
    var reward = 0.0
    /// Model, question and picture format that `features` and `prior` came from; nil until a model has read the screen.
    var featureKey: String?
    var prior: [Float] = []
}

/// Keeps profiles, play records and trained networks in Application Support. Everything stays on the phone.
actor ExperienceStore {
    private let root: URL
    private let fileManager = FileManager.default
    private var cache: [UUID: [PlayRecord]] = [:]
    /// Old model play is dropped first; a person's demonstrations are worth more.
    private let recordLimit: Int

    init(directory: URL? = nil, recordLimit: Int = 4000) {
        root = directory ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Play", isDirectory: true)
        self.recordLimit = recordLimit
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    // MARK: Profiles

    func loadProfiles() -> [PlayProfile] {
        guard let data = try? Data(contentsOf: root.appendingPathComponent("profiles.json")),
              let profiles = try? JSONDecoder().decode([PlayProfile].self, from: data), !profiles.isEmpty
        else { return [.sample()] }
        return profiles
    }

    func saveProfiles(_ profiles: [PlayProfile]) throws {
        try JSONEncoder().encode(profiles).write(to: root.appendingPathComponent("profiles.json"), options: .atomic)
    }

    // MARK: Records

    func records(_ profile: UUID) -> [PlayRecord] {
        if let cached = cache[profile] { return cached }
        let data = try? Data(contentsOf: folder(profile).appendingPathComponent("records.json"))
        let records = data.flatMap { try? JSONDecoder().decode([PlayRecord].self, from: $0) } ?? []
        cache[profile] = records
        return records
    }

    func append(_ record: PlayRecord, image: Data, features: [Float], to profile: UUID) throws {
        try fileManager.createDirectory(at: folder(profile), withIntermediateDirectories: true)
        try image.write(to: imageURL(record.id, profile))
        if !features.isEmpty { try write(features, for: record.id, profile) }
        cache[profile] = records(profile) + [record]
    }

    func update(_ record: PlayRecord, features: [Float]? = nil, in profile: UUID) throws {
        var all = records(profile)
        guard let index = all.firstIndex(where: { $0.id == record.id }) else { return }
        all[index] = record
        cache[profile] = all
        if let features { try write(features, for: record.id, profile) }
    }

    /// Adds a reward to the newest records of a round, such as the good / bad buttons; the latest gets the full amount.
    func addReward(_ reward: Double, toLast count: Int, episode: Int, in profile: UUID) {
        var all = records(profile), amount = reward
        for index in all.indices.reversed().filter({ all[$0].episode == episode && all[$0].source == .model }).prefix(count) {
            all[index].reward += amount
            amount *= 0.6
        }
        cache[profile] = all
    }

    /// Writes the records to disk, after dropping the oldest ones over the limit.
    func save(_ profile: UUID) throws {
        var all = records(profile)
        while all.count > recordLimit {
            let removed = all.remove(at: all.firstIndex { $0.source == .model } ?? 0)
            removeFiles(removed.id, profile)
        }
        cache[profile] = all
        try fileManager.createDirectory(at: folder(profile), withIntermediateDirectories: true)
        try JSONEncoder().encode(all).write(to: folder(profile).appendingPathComponent("records.json"), options: .atomic)
    }

    func image(_ record: UUID, _ profile: UUID) -> Data? { try? Data(contentsOf: imageURL(record, profile)) }

    func features(_ record: UUID, _ profile: UUID) -> [Float]? {
        guard let data = try? Data(contentsOf: featureURL(record, profile)), data.count % 4 == 0 else { return nil }
        return data.withUnsafeBytes { raw in
            (0..<data.count / 4).map { raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
        }
    }

    // MARK: Networks

    /// `name` tells the networks of a game apart: "network" reads the model's view, "grid" only the colour grid.
    func network(_ profile: UUID, name: String = "network") -> PolicyNetwork? {
        guard let data = try? Data(contentsOf: folder(profile).appendingPathComponent("\(name).plist")) else { return nil }
        return try? PropertyListDecoder().decode(PolicyNetwork.self, from: data)
    }

    func saveNetwork(_ network: PolicyNetwork?, _ profile: UUID, name: String = "network") throws {
        let url = folder(profile).appendingPathComponent("\(name).plist")
        guard let network else { try? fileManager.removeItem(at: url); return }
        try fileManager.createDirectory(at: folder(profile), withIntermediateDirectories: true)
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        try encoder.encode(network).write(to: url, options: .atomic)
    }

    /// Deletes what was recorded and learned for a game.
    func erase(_ profile: UUID) {
        cache[profile] = nil
        try? fileManager.removeItem(at: folder(profile))
    }

    // MARK: Files

    private func write(_ features: [Float], for record: UUID, _ profile: UUID) throws {
        try features.withUnsafeBytes { Data($0) }.write(to: featureURL(record, profile))
    }

    private func removeFiles(_ record: UUID, _ profile: UUID) {
        try? fileManager.removeItem(at: imageURL(record, profile))
        try? fileManager.removeItem(at: featureURL(record, profile))
    }

    private func folder(_ profile: UUID) -> URL { root.appendingPathComponent(profile.uuidString, isDirectory: true) }
    private func imageURL(_ record: UUID, _ profile: UUID) -> URL { folder(profile).appendingPathComponent("\(record.uuidString).jpg") }
    private func featureURL(_ record: UUID, _ profile: UUID) -> URL { folder(profile).appendingPathComponent("\(record.uuidString).f32") }
}

/// Turns rewards into training weights.
enum PlayReturns {
    static let discount = 0.6

    /// One weight per record: 1 for a person's action; for the model's, how much better or worse than usual the
    /// following moments went, between -1 and 1. Zero when nothing ever earned a reward, which leaves it out of training.
    static func weights(for records: [PlayRecord]) -> [Float] {
        var returns = [Double](repeating: 0, count: records.count)
        var following: [Int: Double] = [:]
        for index in records.indices.reversed() where records[index].source == .model {
            let record = records[index]
            returns[index] = record.reward + discount * (following[record.episode] ?? 0)
            following[record.episode] = returns[index]
        }
        let played = records.indices.filter { records[$0].source == .model }
        let average = played.reduce(0) { $0 + returns[$1] } / Double(max(played.count, 1))
        let spread = (played.reduce(0) { $0 + pow(returns[$1] - average, 2) } / Double(max(played.count, 1))).squareRoot()
        return records.indices.map { index in
            if records[index].source == .human { return 1 }
            guard spread > 1e-6 else { return 0 }
            return Float(max(-1, min(1, (returns[index] - average) / (2 * spread))))
        }
    }
}
