import SwiftUI

/// Edits a game: its page, what the model is told, the actions it chooses from, and how play is judged.
struct PlayProfileEditor: View {
    @State var profile: PlayProfile
    let isNew: Bool
    let onSave: (PlayProfile) -> Void
    let onDelete: () -> Void
    let onErase: () -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var confirmsErase = false

    /// Core ML models copied to Application Support/CoreML (scripts/coreml), plus the profile's own choice if it is gone.
    private var observationText: Binding<String> {
        Binding {
            profile.observations.joined(separator: "\n")
        } set: { text in
            profile.observations = text.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        }
    }

    private var neuralEngineModels: [String] {
        #if arch(arm64)
        var names = NeuralEngineModel.folders().map(\.lastPathComponent)
        #else
        var names: [String] = []
        #endif
        if !profile.neuralEngineModel.isEmpty, !names.contains(profile.neuralEngineModel) {
            names.append(profile.neuralEngineModel)
        }
        return names
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("ゲーム") {
                    TextField("名前", text: $profile.name)
                    TextField("URL", text: $profile.address)
                        .keyboardType(.URL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                }
                Section {
                    TextField("状況の説明", text: $profile.situation, axis: .vertical)
                    TextField("質問", text: $profile.question, axis: .vertical)
                    TextField("観察（質問 | はいのときの文 | いいえのときの文 | しきい値、1 行に 1 つ）", text: observationText, axis: .vertical)
                    Toggle("直前の操作をモデルに伝える", isOn: $profile.tellsLastMove)
                } header: {
                    Text("モデルへの指示")
                } footer: {
                    Text("モデルは画面の画像とこの説明を読み、下の操作から 1 つを選びます。意思決定モデルは英語で学習されているため、英語で書くと精度が上がりやすいです。"
                        + "観察は、操作を選ぶ前に画面について聞く「はい・いいえ」の質問です。答えに合う文が状況の説明に加わり、"
                        + "学習した補正の手がかりにもなります（1 つにつき判断 1 回分の時間がかかります）。")
                }
                actionsSection
                Section {
                    Stepper("間隔 \(profile.intervalMilliseconds) ms", value: $profile.intervalMilliseconds, in: 0...5000, step: 50)
                    Picker("モデルに見せる画像の幅", selection: $profile.imageWidth) {
                        ForEach(PlayProfile.imageWidths, id: \.self) { Text("\($0) px").tag($0) }
                    }
                    Toggle("高速モード（学習した小さなネットワークだけで操作）", isOn: $profile.fastMode)
                    Toggle("学習した補正を使う（オフでモデルだけと比較）", isOn: $profile.usesLearning)
                    Picker("判断の計算", selection: $profile.neuralEngineModel) {
                        Text("GPU（llama.cpp）").tag("")
                        ForEach(neuralEngineModels, id: \.self) { Text("Neural Engine（\($0)）").tag($0) }
                    }
                    VStack(alignment: .leading) {
                        Text("ランダムな操作の割合 \(Int(profile.exploration * 100))%" + (profile.exploration >= 1 ? "（比較用のランダム操作）" : ""))
                        Slider(value: $profile.exploration, in: 0...1, step: 0.01)
                        Toggle("ゲームオーバーから危険な操作を学ぶ", isOn: $profile.learnsFromGameOver)
                    }
                    TextField("スコアを返す JavaScript（任意）", text: $profile.scoreScript, axis: .vertical)
                        .font(.footnote.monospaced())
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    TextField("ゲームオーバーで true を返す JavaScript（任意）", text: $profile.overScript, axis: .vertical)
                        .font(.footnote.monospaced())
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    Stepper(
                        profile.stallMilliseconds == 0
                            ? "スコアが止まったらゲームオーバー: しない"
                            : "スコアが \(profile.stallMilliseconds) ms 止まったらゲームオーバー",
                        value: $profile.stallMilliseconds, in: 0...3000, step: 100
                    )
                    Stepper(
                        profile.pageSpeed >= 1 ? "ゲームの速さ（検証用）: 等倍" : "ゲームの速さ（検証用）: \(Int(profile.pageSpeed * 100))%",
                        value: $profile.pageSpeed, in: 0.1...1, step: 0.05
                    )
                    Toggle("ゲームオーバーをモデルに判定させる", isOn: $profile.judgeOverWithModel)
                        .disabled(!profile.overScript.isEmpty)
                    Picker("ゲームオーバー後", selection: restartChoice) {
                        Text("ページを再読み込み").tag(-1)
                        ForEach(profile.actions.indices, id: \.self) { Text("「\(profile.actions[$0].id)」をする").tag($0) }
                    }
                    Toggle("ゲームオーバーごとに自動で学習", isOn: $profile.trainsAutomatically)
                } header: {
                    Text("プレイと報酬")
                } footer: {
                    Text(
                        "例: スコアが #score に表示されるなら document.querySelector('#score').textContent。"
                            + "スコアの増加は良い結果、ゲームオーバーと画面が変わらない操作は悪い結果として学習に使います。"
                            + "スクリプトは最上位のページで動くため、別サイトの iframe の中は読めません。"
                            + "画像の幅を小さくすると速くなります（d1-2B で 360 px は約 240 ms、256 px は約 150 ms）。"
                            + "高速モードはモデルを使わず、画面の縮小画像から学習したネットワークだけで数 ms で選びます。"
                            + "使うには先に学習が必要で、画面の見た目だけで決まる単純なゲーム向けです。"
                    )
                }
                if !isNew {
                    Section {
                        Button("記録と学習結果を削除", role: .destructive) { confirmsErase = true }
                        Button("このゲームを削除", role: .destructive) {
                            onDelete()
                            dismiss()
                        }
                    }
                }
            }
            .keyboardDismissible()
            .navigationTitle(isNew ? "新しいゲーム" : "ゲームの設定")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("キャンセル") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("保存") {
                        onSave(profile)
                        dismiss()
                    }
                    .disabled(profile.problem != nil)
                }
            }
            .confirmationDialog("このゲームの記録と学習結果を削除しますか？", isPresented: $confirmsErase, titleVisibility: .visible) {
                Button("削除", role: .destructive) {
                    onErase()
                    dismiss()
                }
            }
        }
    }

    private var actionsSection: some View {
        Section {
            // By position: the name is the identity of an action, and it is edited on the next screen.
            ForEach(profile.actions.indices, id: \.self) { index in
                NavigationLink {
                    PlayActionEditor(action: $profile.actions[index])
                } label: {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(profile.actions[index].id).font(.body.monospaced())
                        Text(profile.actions[index].description).font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            .onDelete { profile.actions.remove(atOffsets: $0) }
            .onMove { profile.actions.move(fromOffsets: $0, toOffset: $1) }
            Menu {
                ForEach(PlayActionPreset.allCases) { preset in
                    Button(preset.title) { profile.actions = preset.actions }
                }
            } label: { Label("操作のセットを選ぶ", systemImage: "square.grid.2x2") }
            Button {
                profile.actions.append(PlayAction(id: "action\(profile.actions.count + 1)", description: "tap the center", gesture: .tap(atX: 0.5, atY: 0.5)))
            } label: { Label("操作を追加", systemImage: "plus") }
        } header: {
            Text("操作（選択肢）")
        } footer: {
            Text(
                (profile.problem.map { $0 + "\n" } ?? "")
                    + "名前はモデルへの選択肢と学習の記録に使います。画面上の位置を指で決めたいときは、"
                    + "プレイ画面左上のメニューの「画面をなぞって操作を追加」を使ってください。"
            )
        }
    }

    private var restartChoice: Binding<Int> {
        Binding {
            profile.restart.flatMap { gesture in profile.actions.firstIndex { $0.gesture == gesture } } ?? -1
        } set: { index in
            profile.restart = profile.actions.indices.contains(index) ? profile.actions[index].gesture : nil
        }
    }
}

struct PlayActionEditor: View {
    @Binding var action: PlayAction

    private enum Kind: String, CaseIterable, Identifiable {
        case wait = "何もしない", tap = "タップ", hold = "長押し", swipe = "スワイプ", key = "キー"
        var id: String { rawValue }
    }

    var body: some View {
        Form {
            Section("名前と説明") {
                TextField("名前（英数字）", text: $action.id)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                TextField("説明（モデルが読みます）", text: $action.description, axis: .vertical)
            }
            Section {
                Picker("種類", selection: kind) {
                    ForEach(Kind.allCases) { Text($0.rawValue).tag($0) }
                }
                parameters
            } header: {
                Text("操作")
            } footer: {
                Text("位置はページの表示領域に対する割合（左上が 0、右下が 1）です。")
            }
        }
        .keyboardDismissible()
        .navigationTitle(action.id)
    }

    @ViewBuilder
    private var parameters: some View {
        switch action.gesture {
        case .wait:
            EmptyView()
        case let .tap(atX, atY):
            point("位置", atX, atY) { action.gesture = .tap(atX: $0, atY: $1) }
        case let .hold(atX, atY, milliseconds):
            point("位置", atX, atY) { action.gesture = .hold(atX: $0, atY: $1, milliseconds: milliseconds) }
            Stepper("長さ \(milliseconds) ms", value: Binding(
                get: { milliseconds }, set: { action.gesture = .hold(atX: atX, atY: atY, milliseconds: $0) }
            ), in: 100...5000, step: 100)
        case let .swipe(fromX, fromY, toX, toY):
            point("始点", fromX, fromY) { action.gesture = .swipe(fromX: $0, fromY: $1, toX: toX, toY: toY) }
            point("終点", toX, toY) { action.gesture = .swipe(fromX: fromX, fromY: fromY, toX: $0, toY: $1) }
        case let .key(name):
            TextField("キー（ArrowLeft, Enter, \" \" など）", text: Binding(get: { name }, set: { action.gesture = .key($0) }))
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
        }
    }

    private func point(_ title: String, _ atX: Double, _ atY: Double, _ set: @escaping (Double, Double) -> Void) -> some View {
        VStack(alignment: .leading) {
            Text("\(title)  横 \(atX, specifier: "%.2f") · 縦 \(atY, specifier: "%.2f")")
            Slider(value: Binding(get: { atX }, set: { set($0, atY) }), in: 0...1, step: 0.01)
            Slider(value: Binding(get: { atY }, set: { set(atX, $0) }), in: 0...1, step: 0.01)
        }
    }

    private var kind: Binding<Kind> {
        Binding {
            switch action.gesture {
            case .wait: return .wait
            case .tap: return .tap
            case .hold: return .hold
            case .swipe: return .swipe
            case .key: return .key
            }
        } set: { kind in
            switch kind {
            case .wait: action.gesture = .wait
            case .tap: action.gesture = .tap(atX: 0.5, atY: 0.5)
            case .hold: action.gesture = .hold(atX: 0.5, atY: 0.5, milliseconds: 600)
            case .swipe: action.gesture = .swipe(fromX: 0.5, fromY: 0.65, toX: 0.5, toY: 0.35)
            case .key: action.gesture = .key("ArrowUp")
            }
        }
    }
}
