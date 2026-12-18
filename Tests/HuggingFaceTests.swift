import Foundation
import XCTest
@testable import iPhoneLocalAI

final class HuggingFaceTests: XCTestCase {
    func testSearchResultsDecodeWithMixedGatedValues() throws {
        let json = #"""
        [
          {"id": "ggml-org/gemma-4-E2B-it-GGUF", "downloads": 1200, "likes": 34, "gated": false},
          {"id": "google/gemma-4-e2b-it", "downloads": 5, "gated": "manual"},
          {"id": "someone/minimal"}
        ]
        """#
        let models = try JSONDecoder().decode([HuggingFaceModelSummary].self, from: Data(json.utf8))
        XCTAssertEqual(models, [
            HuggingFaceModelSummary(id: "ggml-org/gemma-4-E2B-it-GGUF", downloads: 1200, likes: 34, gated: false),
            HuggingFaceModelSummary(id: "google/gemma-4-e2b-it", downloads: 5, likes: 0, gated: true),
            HuggingFaceModelSummary(id: "someone/minimal")
        ])
    }

    func testFileListKeepsModelFilesAndPutsProjectorsLast() throws {
        let json = #"""
        [
          {"type": "file", "path": "README.md", "size": 1200},
          {"type": "directory", "path": "onnx", "size": 0},
          {"type": "file", "path": "mmproj-model-Q8_0.gguf", "size": 135, "lfs": {"size": 532000000}},
          {"type": "file", "path": "model-Q8_0.gguf", "size": 135, "lfs": {"size": 4700000000}},
          {"type": "file", "path": "sub/model-Q4_0.GGUF", "size": 135, "lfs": {"size": 2700000000}},
          {"type": "file", "path": "model.litertlm", "size": 2588147712}
        ]
        """#
        let files = try HuggingFaceClient.decodeFiles(Data(json.utf8))
        XCTAssertEqual(files.map(\.path), ["model.litertlm", "sub/model-Q4_0.GGUF", "model-Q8_0.gguf", "mmproj-model-Q8_0.gguf"])
        XCTAssertEqual(files.map(\.sizeBytes), [2_588_147_712, 2_700_000_000, 4_700_000_000, 532_000_000])
        XCTAssertEqual(files[1].fileName, "model-Q4_0.GGUF")
        XCTAssertEqual(files[1].baseName, "model-Q4_0")
        XCTAssertEqual(files.map(\.isProjector), [false, false, false, true])
        XCTAssertEqual(files.map(\.isDrafter), [false, false, false, false])
        XCTAssertTrue(HuggingFaceFile(path: "MTP/mtp-gemma-4-E4B-it-Q4_0.gguf", sizeBytes: 59_000_000).isDrafter)
    }

    func testURLsAreBuiltOnlyForValidRepositoriesAndModelFiles() {
        XCTAssertEqual(
            HuggingFaceClient.downloadURL(repository: "Qwen/Qwen2.5-0.5B-Instruct-GGUF", path: "sub dir/model q4.gguf")?.absoluteString,
            "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/sub%20dir/model%20q4.gguf"
        )
        XCTAssertEqual(
            HuggingFaceClient.treeURL(repository: "ggml-org/gemma-4-E2B-it-GGUF")?.absoluteString,
            "https://huggingface.co/api/models/ggml-org/gemma-4-E2B-it-GGUF/tree/main?recursive=true"
        )
        XCTAssertNil(HuggingFaceClient.downloadURL(repository: "no-owner", path: "model.gguf"))
        XCTAssertNil(HuggingFaceClient.downloadURL(repository: "owner/name/extra", path: "model.gguf"))
        XCTAssertNil(HuggingFaceClient.downloadURL(repository: "owner/name", path: "../model.gguf"))
        XCTAssertNil(HuggingFaceClient.downloadURL(repository: "owner/name", path: "config.json"))
        XCTAssertNil(HuggingFaceClient.downloadURL(repository: "owner/name", revision: "a/b", path: "model.gguf"))

        let search = HuggingFaceClient.searchURL(query: " gemma 4 ", ggufOnly: true)
        let items = URLComponents(url: search!, resolvingAgainstBaseURL: false)?.queryItems ?? []
        XCTAssertTrue(items.contains(URLQueryItem(name: "search", value: "gemma 4")))
        XCTAssertTrue(items.contains(URLQueryItem(name: "filter", value: "gguf")))
        let all = HuggingFaceClient.searchURL(query: "", ggufOnly: false)
        XCTAssertEqual(URLComponents(url: all!, resolvingAgainstBaseURL: false)?.queryItems?.map(\.name), ["sort", "direction", "limit"])
    }

    func testUseFilterAddsTaskTagAndMergesResultsByDownloads() {
        let url = HuggingFaceClient.searchURL(query: "gemma", ggufOnly: true, pipelineTag: "image-text-to-text")
        let items = URLComponents(url: url!, resolvingAgainstBaseURL: false)?.queryItems ?? []
        XCTAssertTrue(items.contains(URLQueryItem(name: "pipeline_tag", value: "image-text-to-text")))
        XCTAssertEqual(ModelUse.any.pipelineTags, [])
        XCTAssertEqual(ModelUse.decision.tags, ["decision-model", "visual-decision-model"])
        let decision = HuggingFaceClient.searchURL(query: "", ggufOnly: true, tag: "decision-model")?.absoluteString ?? ""
        XCTAssertTrue(decision.contains("filter=gguf&filter=decision-model"), decision)
        XCTAssertEqual(ModelUse.vision.pipelineTags, ["image-text-to-text", "any-to-any"])
        XCTAssertEqual(ModelUse.supported(pipelineTag: "any-to-any"), .vision)
        XCTAssertEqual(ModelUse.supported(pipelineTag: "text-generation"), .text)
        XCTAssertNil(ModelUse.supported(pipelineTag: "automatic-speech-recognition"))

        let merged = HuggingFaceClient.merged([
            HuggingFaceModelSummary(id: "a/vision", downloads: 10, pipelineTag: "image-text-to-text"),
            HuggingFaceModelSummary(id: "b/any", downloads: 30, pipelineTag: "any-to-any"),
            HuggingFaceModelSummary(id: "a/vision", downloads: 10, pipelineTag: "image-text-to-text"),
            HuggingFaceModelSummary(id: "c/any", downloads: 20, pipelineTag: "any-to-any")
        ], limit: 2)
        XCTAssertEqual(merged.map(\.id), ["b/any", "c/any"])
        // Tagged decision models come before ordinary image models, however often those are downloaded.
        XCTAssertEqual(ModelUse.decision.pipelineTags, ModelUse.vision.pipelineTags)
        let decisionFirst = HuggingFaceClient.merged([
            HuggingFaceModelSummary(id: "b/any", downloads: 30, pipelineTag: "any-to-any"),
            HuggingFaceModelSummary(id: "d/d1", downloads: 5, pipelineTag: "image-text-to-text")
        ], first: ["d/d1"])
        XCTAssertEqual(decisionFirst.map(\.id), ["d/d1", "b/any"])

        let json = #"[{"id": "x/y", "pipeline_tag": "image-text-to-text"}]"#
        let decoded = try? JSONDecoder().decode([HuggingFaceModelSummary].self, from: Data(json.utf8))
        XCTAssertEqual(decoded?.first?.pipelineTag, "image-text-to-text")
    }

    func testFitEstimateComparesFileSizeWithDeviceMemory() {
        let eightGigabytes: UInt64 = 8 * 1_073_741_824
        XCTAssertEqual(ModelFit.estimate(sizeBytes: 2_800_000_000, physicalMemory: eightGigabytes), .comfortable)
        XCTAssertEqual(ModelFit.estimate(sizeBytes: 4_700_000_000, physicalMemory: eightGigabytes), .tight)
        XCTAssertEqual(ModelFit.estimate(sizeBytes: 8_700_000_000, physicalMemory: eightGigabytes), .tooLarge)
    }

    @MainActor
    func testDownloaderRejectsFilesThatAreNotModels() {
        let downloader = ModelDownloader()
        for (repository, path) in [("owner/name", "notes.txt"), ("not a repository", "model.gguf")] {
            do {
                try downloader.enqueue(repository: repository, path: path, sizeBytes: 10)
                XCTFail("Expected \(repository)/\(path) to be rejected")
            } catch {
                XCTAssertEqual(error as? HuggingFaceError, .invalidRepository)
            }
        }
        XCTAssertTrue(downloader.downloads.isEmpty)
    }

    func testProjectorGoesToTheModelItIsNamedAfter() {
        let models = ["onejev1.6-4b.q4_k_m", "onejev1.6-0.8b.q4_k_m", "d1-2b-q4_k_m"]
        XCTAssertEqual(ModelManager.projectorMatch("OneJev1.6-0.8B.mmproj-Q8_0.gguf", models: models), 1)
        XCTAssertEqual(ModelManager.projectorMatch("OneJev1.6-4B.mmproj-Q8_0.gguf", models: models), 0)
        XCTAssertEqual(ModelManager.projectorMatch("mmproj-d1-2B-Q8_0.gguf", models: models), 2)
        // A generic name leaves the choice to the import order.
        XCTAssertNil(ModelManager.projectorMatch("mmproj-model-f16.gguf", models: models))
    }
}
