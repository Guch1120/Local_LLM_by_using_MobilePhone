import Charts
import SwiftUI

/// The Play tab: a browser for any game, where the loaded decision model looks at the screen and operates it.
struct PlayView: View {
    @EnvironmentObject private var appState: AppState
    @StateObject private var controller = PlayController()
    @State private var addressText = ""
    @State private var editing: PlayProfile?
    @State private var showsDetails = false

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                PlayAddressBar(page: controller.page, text: $addressText)
                PlayWebView(page: controller.page)
                panel
            }
            .navigationTitle(controller.profile?.name ?? "プレイ")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { toolbar }
            .sheet(item: $editing) { profile in
                PlayProfileEditor(profile: profile, isNew: !controller.profiles.contains { $0.id == profile.id }) { edited in
                    Task { await controller.save(edited) }
                } onDelete: {
                    Task { await controller.delete(profile.id) }
                } onErase: {
                    Task { await controller.eraseLearning() }
                }
            }
            .sheet(isPresented: $showsDetails) { PlayDetailsView(controller: controller) }
        }
        .task {
            await controller.attach(appState)
            addressText = controller.profile?.address ?? ""
        }
        .onDisappear { controller.stop() }
    }

    @ToolbarContentBuilder
    private var toolbar: some ToolbarContent {
        ToolbarItem(placement: .topBarLeading) {
            Menu {
                Picker("ゲーム", selection: Binding(
                    get: { controller.selectedID },
                    set: { id in
                        controller.selectedID = id
                        Task {
                            await controller.selectionChanged()
                            addressText = controller.profile?.address ?? ""
                        }
                    }
                )) {
                    ForEach(controller.profiles) { Text($0.name).tag(Optional($0.id)) }
                }
                Button {
                    var profile = PlayProfile.blank()
                    let current = controller.page.address
                    if current.hasPrefix("http") { profile.address = current }
                    editing = profile
                } label: { Label("このページで新しいゲーム", systemImage: "plus") }
                Button { controller.pickAction() } label: { Label("画面をなぞって操作を追加", systemImage: "hand.tap") }
            } label: { Image(systemName: "list.bullet") }
            .accessibilityLabel("ゲームを選ぶ")
            .disabled(controller.mode != .idle)
        }
        ToolbarItemGroup(placement: .topBarTrailing) {
            modelMenu
            Button { showsDetails = true } label: { Image(systemName: "chart.bar") }
                .accessibilityLabel("記録と学習")
            Button { editing = controller.profile } label: { Image(systemName: "slider.horizontal.3") }
                .accessibilityLabel("ゲームの設定")
                .disabled(controller.mode != .idle || controller.profile == nil)
        }
    }

    /// Installed models that can read images; any of them can play, and each keeps its own learning.
    private var modelMenu: some View {
        let models = appState.installedModels.filter { $0.projectorPath != nil }
        return Menu {
            Section("画面を見て操作するモデル") {
                ForEach(models) { model in
                    Button {
                        Task { await controller.switchModel(model.id) }
                    } label: {
                        if model.id == controller.modelName {
                            Label(model.name, systemImage: "checkmark")
                        } else {
                            Text(model.name)
                        }
                    }
                }
            }
            if models.isEmpty {
                Text("画像を読めるモデルがありません。モデルタブの Hugging Face 検索（用途「意思決定」）から mmproj と一緒に入れてください。")
            }
        } label: {
            Image(systemName: appState.modelLoading ? "hourglass" : "cpu")
        }
        .accessibilityLabel("モデルを選ぶ")
        .disabled(controller.mode != .idle || appState.modelLoading)
    }

    private var panel: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                switch controller.mode {
                case .idle:
                    Button { controller.startPlaying() } label: { Label("モデルが操作", systemImage: "play.fill") }
                        .buttonStyle(.borderedProminent)
                    Button { controller.startRecording() } label: { Label("自分で操作", systemImage: "record.circle") }
                        .buttonStyle(.bordered)
                    Button { controller.tryOnce() } label: { Image(systemName: "eye") }
                        .buttonStyle(.bordered)
                        .accessibilityLabel("試す")
                        .accessibilityHint("今の画面でモデルが選ぶ操作を表示します。操作はしません。")
                    Spacer(minLength: 0)
                    Button { controller.startTraining() } label: { Label("学習", systemImage: "brain") }
                        .buttonStyle(.bordered)
                case .playing:
                    Button { controller.stop() } label: { Label("停止", systemImage: "stop.fill") }
                        .buttonStyle(.borderedProminent)
                        .tint(.red)
                    Spacer(minLength: 0)
                    Button { controller.judge(true) } label: { Image(systemName: "hand.thumbsup") }
                        .buttonStyle(.bordered)
                        .accessibilityLabel("良い操作")
                    Button { controller.judge(false) } label: { Image(systemName: "hand.thumbsdown") }
                        .buttonStyle(.bordered)
                        .accessibilityLabel("悪い操作")
                case .recording, .pickingAction:
                    Button { controller.stop() } label: { Label("終了", systemImage: "stop.fill") }
                        .buttonStyle(.borderedProminent)
                        .tint(.red)
                    Spacer(minLength: 0)
                    Text(controller.mode == .recording ? "記録中 · デモ \(controller.humanRecords) 件" : "操作を追加")
                        .font(.footnote)
                case .training:
                    ProgressView(value: controller.trainingProgress ?? 0)
                    Button { controller.stop() } label: { Image(systemName: "xmark.circle") }
                        .accessibilityLabel("学習を中止")
                }
            }
            .controlSize(.small)
            .lineLimit(1)
            .minimumScaleFactor(0.8)
            // Always the same height, so the page does not change size when the first choice arrives.
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(controller.choices) { choice in
                        Text("\(choice.id) \(Int((choice.probability * 100).rounded()))%")
                            .font(.caption.monospacedDigit())
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(
                                (choice.chosen ? Color.accentColor : Color.secondary).opacity(0.1 + 0.5 * choice.probability),
                                in: Capsule()
                            )
                    }
                }
            }
            .frame(height: 22)
            Text(summary)
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(2)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(.bar)
    }

    private var summary: String {
        var parts: [String] = []
        if !controller.status.isEmpty { parts.append(controller.status) }
        if controller.mode == .playing {
            parts.append("\(controller.steps) 手")
            if let score = controller.score { parts.append("スコア \(score.formatted())") }
            if let time = controller.lastMilliseconds {
                var text = "\(Int(time)) ms/手"
                if let shot = controller.lastShotMilliseconds, let choice = controller.lastChoiceMilliseconds {
                    text += "（撮影 \(Int(shot))・判断 \(Int(choice))）"
                }
                parts.append(text)
            }
            parts.append(controller.fastActive ? "高速モード" : controller.networkActive ? "学習済みの補正あり" : "モデルのみ")
        } else if controller.mode == .idle, controller.status.isEmpty {
            parts.append(controller.modelName.map { "モデル: \($0)" } ?? "モデルが読み込まれていません")
        }
        return parts.joined(separator: " · ")
    }
}

/// The address field, which follows the page as it navigates, and the page's load errors.
private struct PlayAddressBar: View {
    @ObservedObject var page: PlayPage
    @Binding var text: String
    @FocusState private var focused: Bool

    var body: some View {
        VStack(spacing: 4) {
            HStack(spacing: 8) {
                TextField("URL を入力（例: https://play2048.co）", text: $text)
                    .textFieldStyle(.roundedBorder)
                    .keyboardType(.URL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .submitLabel(.go)
                    .focused($focused)
                    .onSubmit { page.open(text) }
                if page.loading {
                    ProgressView()
                } else {
                    Button { page.reload() } label: { Image(systemName: "arrow.clockwise") }
                        .accessibilityLabel("再読み込み")
                }
            }
            if let error = page.loadError {
                Text(error)
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .onChange(of: page.address) { _, address in
            if !focused { text = address }
        }
    }
}

/// Records, results and what the learning did, for the current game.
struct PlayDetailsView: View {
    @ObservedObject var controller: PlayController
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                PlayChartsSections(games: controller.gameHistory, trainings: controller.trainingHistory)
                Section("記録") {
                    LabeledContent("自分の操作（デモ）", value: "\(controller.humanRecords) 件")
                    LabeledContent("モデルの操作", value: "\(controller.modelRecords) 件")
                    LabeledContent("このセッションのゲーム数", value: "\(controller.games)")
                    if !controller.recentScores.isEmpty {
                        let average = controller.recentScores.reduce(0, +) / Double(controller.recentScores.count)
                        LabeledContent(
                            "直近 \(controller.recentScores.count) ゲームの平均スコア",
                            value: average.formatted(.number.precision(.fractionLength(1)))
                        )
                        LabeledContent("最近のスコア", value: controller.recentScores.suffix(8).map { $0.formatted() }.joined(separator: ", "))
                    }
                }
                Section {
                    LabeledContent("学習済みの補正", value: controller.networkActive ? "使用中" : "なし（またはモデル・設定が変わった）")
                    if let report = controller.report {
                        LabeledContent("学習に使った記録", value: "\(report.samples) 件")
                        if let before = report.baselineAccuracy, let after = report.learnedAccuracy {
                            LabeledContent(
                                "検証用（新しい \(report.validationSamples) 件）の一致率（学習前 → 後）",
                                value: "\(Int(before * 100))% → \(Int(after * 100))%"
                            )
                        }
                    }
                } header: {
                    Text("学習")
                } footer: {
                    Text(
                        "学習はすべてこの iPhone 上で行います。モデル本体の重みは変えず、モデルが画面を読んだ結果（次の語のスコアの一部）と"
                            + "画面の縮小画像から、そのゲーム用の小さなネットワークを学習して、モデルの選択を補正します。"
                            + "自分で操作した記録はお手本として、モデルの操作はスコアの増減・ゲームオーバー・良い/悪いボタンを報酬として使います。"
                            + "一致率は、学習に使わずに取っておいた新しい記録（デモが 10 件以上あればデモの最新 2 割）と、"
                            + "選ぶ操作がどれだけ一致するかです。デモは件数が少なくても効くよう、重みを引き上げて学習します。"
                    )
                }
            }
            .navigationTitle("記録と学習")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("閉じる") { dismiss() } }
        }
    }
}

/// Charts of how learning changes the play: the score of every game, and the loss curves of the trainings.
struct PlayChartsSections: View {
    let games: [GameResult]
    let trainings: [TrainingRun]
    @State private var network = "network"
    @State private var window = 10

    private struct ScorePoint: Identifiable {
        let id: Int
        let game: Int
        let score: Double
        let average: Double
        let policy: String
    }

    private var points: [ScorePoint] {
        let scored = games.enumerated().compactMap { index, game in game.score.map { (index + 1, $0, game.policy) } }
        var result: [ScorePoint] = []
        for policy in GameResult.Policy.allCases {
            let own = scored.filter { $0.2 == policy }
            let averages = PlayStats.movingAverage(own.map(\.1), window: window)
            result += zip(own, averages).map { ScorePoint(id: $0.0.0, game: $0.0.0, score: $0.0.1, average: $0.1, policy: policy.title) }
        }
        return result.sorted { $0.game < $1.game }
    }

    var body: some View {
        Section {
            if points.isEmpty {
                Text("ゲームオーバーまで遊ぶと、ゲームごとのスコアがここに並びます。").foregroundStyle(.secondary)
            } else {
                Chart(points) { point in
                    PointMark(x: .value("ゲーム", point.game), y: .value("スコア", point.score))
                        .foregroundStyle(by: .value("操作", point.policy))
                        .opacity(0.35)
                        .symbolSize(18)
                    LineMark(x: .value("ゲーム", point.game), y: .value("移動平均", point.average))
                        .foregroundStyle(by: .value("操作", point.policy))
                        .lineStyle(StrokeStyle(lineWidth: 2.5))
                        .interpolationMethod(.monotone)
                }
                .chartXAxisLabel("ゲーム（古い順）")
                .chartYAxisLabel("スコア")
                .frame(height: 220)
                Stepper("移動平均 \(window) ゲーム", value: $window, in: 1...50)
                ForEach(GameResult.Policy.allCases, id: \.self) { policy in
                    let scores = games.filter { $0.policy == policy }.compactMap(\.score)
                    if let summary = PlayStats.summary(scores) {
                        LabeledContent(
                            "\(policy.title)（\(scores.count) ゲーム）",
                            value: "平均 \(summary.mean.formatted(.number.precision(.fractionLength(0))))"
                                + " ± \(summary.standardError.formatted(.number.precision(.fractionLength(0))))"
                        )
                    }
                }
            }
        } header: {
            Text("スコアの推移")
        } footer: {
            Text("点は 1 ゲームのスコア、線は操作のしかたごとの移動平均です。± は平均の標準誤差。"
                + "比べるときは、編集画面で「学習した補正を使う」をオフ（モデルのみ）や、ランダムな操作の割合 100%（ランダム）にして遊ばせてください。")
        }
        Section {
            Picker("ネットワーク", selection: $network) {
                Text("モデルの補正").tag("network")
                Text("高速モード").tag(PlayController.gridNetworkName)
            }
            .pickerStyle(.segmented)
            let runs = trainings.filter { $0.network == network }
            if let last = runs.last {
                Chart {
                    ForEach(Array(last.trainingLoss.enumerated()).filter { $0.element > 0 }, id: \.offset) { index, loss in
                        LineMark(x: .value("パス", last.pass(index, of: last.trainingLoss.count)), y: .value("ロス", loss))
                            .foregroundStyle(by: .value("データ", "学習用"))
                    }
                    ForEach(Array(last.validationLoss.enumerated()).filter { $0.element > 0 }, id: \.offset) { index, loss in
                        LineMark(x: .value("パス", last.pass(index, of: last.validationLoss.count)), y: .value("ロス", loss))
                            .foregroundStyle(by: .value("データ", "検証用"))
                    }
                    if let kept = last.keptPass {
                        RuleMark(x: .value("パス", Double(kept)))
                            .foregroundStyle(.secondary)
                            .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 3]))
                            .annotation(position: .top, alignment: .leading) { Text("採用").font(.caption2) }
                    }
                }
                .chartYScale(type: .log)
                .chartXAxisLabel("学習のパス（最新の学習、\(last.samples) 件）")
                .chartYAxisLabel("ロス（対数）")
                .frame(height: 200)
                if runs.count > 1 {
                    Chart {
                        ForEach(Array(runs.enumerated()), id: \.offset) { index, run in
                            if let before = run.baselineAccuracy {
                                LineMark(x: .value("学習", index + 1), y: .value("一致率", before * 100))
                                    .foregroundStyle(by: .value("", "学習前"))
                            }
                            if let after = run.learnedAccuracy {
                                LineMark(x: .value("学習", index + 1), y: .value("一致率", after * 100))
                                    .foregroundStyle(by: .value("", "学習後"))
                            }
                        }
                    }
                    .chartXAxisLabel("学習の回数（古い順）")
                    .chartYAxisLabel("検証用の一致率 %")
                    .chartYScale(domain: 0...100)
                    .frame(height: 160)
                }
            } else {
                Text("まだ学習していません。").foregroundStyle(.secondary)
            }
        } header: {
            Text("学習の推移")
        } footer: {
            Text("ロスは重み付きの負の対数尤度で、縦軸は対数です（良い手はその手の確率、悪い手は他の手の確率を上げるほど下がる）。"
                + "検証用は学習に使わずに取っておいた新しい記録で、学習用だけ下がって検証用が上がるなら覚えすぎです。"
                + "検証用が 30 件以上あるときは、検証用のロスが最も低いパスのネットワークを採用します（点線）。")
        }
    }
}
