#if arch(arm64)
import CoreML
import SwiftUI

/// Measures a decision model converted to Core ML on the Neural Engine, the GPU and both, against llama.cpp's own
/// logits for the same inputs. The model folders are copied into Application Support/CoreML from the PC.
struct NeuralEngineView: View {
    @EnvironmentObject private var appState: AppState
    @State private var folders: [URL] = []
    @State private var reports: [NeuralEngineReport] = []
    @State private var running: String?

    var body: some View {
        List {
            Section {
                if folders.isEmpty {
                    Text("Core ML のモデルがありません。PC で変換したフォルダを Application Support/CoreML に入れてください。")
                        .foregroundStyle(.secondary)
                }
                ForEach(folders, id: \.self) { folder in
                    Button("「\(folder.lastPathComponent)」を計測") { Task { await measure(folder) } }
                        .disabled(running != nil)
                }
                if let running { Label(running, systemImage: "hourglass") }
            } footer: {
                Text(
                    "同じ入力で、llama.cpp（GPU）が出したスコアとの差と、答え（A/B/C）が一致した数も調べます。"
                        + "メモリを空けるため、読み込み中の llama.cpp のモデルは外します。初回は端末上でのコンパイルに時間がかかります。"
                )
            }
            ForEach(reports) { report in
                Section(report.units) {
                    if let error = report.error {
                        Text(error).foregroundStyle(.red)
                    } else {
                        LabeledContent("1 回の判断（部分の合計）", value: String(format: "%.1f ms", report.totalMilliseconds))
                        let parts = report.chunkMilliseconds.map { String(format: "%.1f", $0) }
                        LabeledContent("部分ごと（ms）", value: parts.joined(separator: " / "))
                        let memory = report.chunkMegabytes.map { String(format: "%.0f", $0) }
                        LabeledContent("部分ごとのメモリ（MB）", value: memory.joined(separator: " / "))
                        ForEach(Array(report.placements.enumerated()), id: \.offset) { index, placement in
                            LabeledContent("部分 \(index + 1) の処理先", value: placement)
                        }
                        LabeledContent("読み込み", value: String(format: "%.1f s", report.loadSeconds))
                        if let difference = report.maxDifference, let same = report.sameAnswers,
                           let checked = report.checked {
                            LabeledContent("llama.cpp との差（最大）", value: String(format: "%.3f", difference))
                            LabeledContent("答えの一致", value: "\(same)/\(checked)")
                        }
                    }
                    LabeledContent("発熱状態（前→後）", value: report.thermalState)
                }
            }
        }
        .navigationTitle("Neural Engine の計測")
        .onAppear { folders = NeuralEngineModel.folders() }
    }

    private func measure(_ folder: URL) async {
        reports = []
        // A 2B model on the Neural Engine and llama.cpp's copy do not fit together under the app's memory limit.
        running = "llama.cpp のモデルを外しています…"
        await appState.unloadModel()
        for choice in NeuralEngineReport.choices {
            running = "\(choice.0) で計測中…"
            let report = await Task.detached(priority: .userInitiated) {
                await NeuralEngineReport.measure(folder: folder, units: choice)
            }.value
            reports.append(report)
        }
        running = nil
        if let data = try? JSONEncoder().encode(reports) {
            try? data.write(to: folder.appendingPathComponent("benchmark.json"))
        }
    }
}
#endif
