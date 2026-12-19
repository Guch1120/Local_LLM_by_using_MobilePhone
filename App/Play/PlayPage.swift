import SwiftUI
import UIKit.UIGestureRecognizerSubclass
import WebKit

/// The game page: a web view that the app can look at (snapshots) and operate (synthetic touches and keys), and whose
/// real touches can be recorded as demonstrations.
@MainActor
final class PlayPage: NSObject, ObservableObject, WKNavigationDelegate, WKScriptMessageHandler {
    let webView: WKWebView
    @Published private(set) var address = ""
    @Published private(set) var loading = false
    @Published private(set) var loadError: String?
    /// Called with every input a person gives the page, in fractions of the page's size.
    var onInput: ((ObservedInput) -> Void)?
    /// Called once when a person touches the page, before the touch reaches the game.
    var onTouchBegan: (() -> Void)?

    /// Proves to the scripts in other frames that a forwarded input comes from this page's script.
    private let token = UUID().uuidString
    private let observer = TouchObserver(target: nil, action: nil)
    private let controller = WKUserContentController()
    private var clockSpeed = 1.0

    override init() {
        let configuration = WKWebViewConfiguration()
        configuration.allowsInlineMediaPlayback = true
        configuration.mediaTypesRequiringUserActionForPlayback = []
        configuration.websiteDataStore = .default()
        // The web view copies its configuration when it is created, so the controller is set before; scripts and
        // handlers added to the same controller later still apply.
        configuration.userContentController = controller
        webView = WKWebView(frame: .zero, configuration: configuration)
        super.init()
        addScripts(clockSpeed: 1)
        // A weak proxy: the content controller would otherwise keep this object alive forever.
        controller.add(WeakMessageHandler(self), name: "localAIPlay")
        webView.navigationDelegate = self
        webView.allowsBackForwardNavigationGestures = true
        webView.scrollView.contentInsetAdjustmentBehavior = .never
        webView.isInspectable = true
        observer.page = self
        observer.cancelsTouchesInView = false
        observer.delaysTouchesBegan = false
        observer.delaysTouchesEnded = false
        observer.delegate = observer
        webView.addGestureRecognizer(observer)
    }

    /// The page's own script, and with a speed below 1 the one that slows its clock. Applies from the next load.
    private func addScripts(clockSpeed: Double) {
        controller.removeAllUserScripts()
        controller.addUserScript(WKUserScript(
            source: Self.script.replacingOccurrences(of: "__TOKEN__", with: token),
            injectionTime: .atDocumentStart, forMainFrameOnly: false
        ))
        guard clockSpeed < 1 else { return }
        // Animation frame times and performance.now run slower from the moment the page starts: a game that moves by
        // the time between frames moves slower; one that moves a fixed step per frame does not.
        let source = """
        (() => {
          const speed = \(clockSpeed);
          const frame = window.requestAnimationFrame.bind(window), now = performance.now.bind(performance);
          const start = now(), slow = t => start + (t - start) * speed;
          performance.now = () => slow(now());
          window.requestAnimationFrame = callback => frame(t => callback(slow(t)));
        })();
        """
        controller.addUserScript(WKUserScript(source: source, injectionTime: .atDocumentStart, forMainFrameOnly: false))
    }


    // MARK: Navigation

    /// Opens a web address, `sample:lane-dodge`, or a search for anything else. `clockSpeed` sets how fast the page's
    /// clock runs (1: as usual); nil keeps the last one.
    func open(_ text: String, clockSpeed speed: Double? = nil) {
        if let speed, speed != clockSpeed {
            clockSpeed = speed
            addScripts(clockSpeed: speed)
        }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        loadError = nil
        if trimmed == PlayProfile.sampleAddress {
            if let url = Bundle.main.url(forResource: "lane-dodge", withExtension: "html") {
                webView.loadFileURL(url, allowingReadAccessTo: url.deletingLastPathComponent())
            } else {
                loadError = "サンプルゲームがアプリに含まれていません。"
            }
            return
        }
        guard let url = Self.url(from: trimmed) else {
            loadError = "URL を解釈できません: \(trimmed)"
            return
        }
        webView.load(URLRequest(url: url))
    }

    static func url(from text: String) -> URL? {
        guard !text.isEmpty else { return nil }
        if let url = URL(string: text), let scheme = url.scheme?.lowercased(), ["http", "https"].contains(scheme), url.host != nil {
            return url
        }
        if !text.contains(" "), text.contains("."), let url = URL(string: "https://" + text), url.host != nil { return url }
        var search = URLComponents(string: "https://duckduckgo.com/")
        search?.queryItems = [URLQueryItem(name: "q", value: text)]
        return search?.url
    }

    func reload() { webView.reload() }

    func webView(_ webView: WKWebView, didStartProvisionalNavigation navigation: WKNavigation?) {
        loading = true
        loadError = nil
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation?) {
        loading = false
        address = webView.url.map { $0.isFileURL ? PlayProfile.sampleAddress : $0.absoluteString } ?? ""
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation?, withError error: Error) { failed(error) }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation?, withError error: Error) {
        failed(error)
    }

    private func failed(_ error: Error) {
        loading = false
        if (error as NSError).code != NSURLErrorCancelled { loadError = error.localizedDescription }
    }

    /// Links that leave the web (app stores, mail, phone numbers) are not followed: the page would leave the app.
    func webView(
        _ webView: WKWebView, decidePolicyFor action: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        let scheme = action.request.url?.scheme?.lowercased() ?? ""
        decisionHandler(["http", "https", "file", "about", "blob", "data"].contains(scheme) ? .allow : .cancel)
    }

    // MARK: Looking

    /// The visible page as a JPEG, `width` pixels wide.
    func snapshot(width: CGFloat = 360) async -> (jpeg: Data, image: CGImage)? {
        guard webView.bounds.width > 0 else { return nil }
        let configuration = WKSnapshotConfiguration()
        configuration.snapshotWidth = NSNumber(value: Double(width / max(webView.window?.screen.scale ?? 3, 1)))
        configuration.afterScreenUpdates = false
        guard let image = try? await webView.takeSnapshot(configuration: configuration),
              let rendered = Self.render(image, width: width) else { return nil }
        guard let data = UIImage(cgImage: rendered).jpegData(compressionQuality: 0.8) else { return nil }
        return (data, rendered)
    }

    /// Draws at an exact pixel size, so that every frame of a game has the same shape.
    private static func render(_ image: UIImage, width: CGFloat) -> CGImage? {
        guard image.size.width > 0 else { return nil }
        let size = CGSize(width: width, height: (image.size.height * width / image.size.width).rounded())
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        return UIGraphicsImageRenderer(size: size, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: size))
        }.cgImage
    }

    /// Runs a script in the page and returns its value as a number or a truth value. nil when it failed.
    func evaluate(_ script: String) async -> Any? {
        guard !script.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        let wrapped = "try { const value = (function () { return (\(script)); })(); "
            + "return typeof value === 'number' || typeof value === 'boolean' ? value : String(value ?? ''); } catch (e) { return ''; }"
        let value = try? await webView.callAsyncJavaScript(wrapped, contentWorld: .page)
        return (value as? String)?.isEmpty == true ? nil : value
    }

    // MARK: Acting

    func perform(_ gesture: PlayGesture) async {
        let call: String
        switch gesture {
        case .wait: return
        case let .tap(atX, atY): call = "tap(\(atX), \(atY), 50)"
        case let .hold(atX, atY, milliseconds): call = "tap(\(atX), \(atY), \(max(milliseconds, 50)))"
        case let .swipe(fromX, fromY, toX, toY): call = "swipe(\(fromX), \(fromY), \(toX), \(toY))"
        case let .key(name):
            let quoted = (try? JSONEncoder().encode(name)).flatMap { String(data: $0, encoding: .utf8) } ?? "\"\""
            call = "key(\(quoted))"
        }
        _ = try? await webView.callAsyncJavaScript(
            "if (window.__localAIPlay) { await window.__localAIPlay.\(call); } return true;", contentWorld: .page
        )
    }

    // MARK: Watching a person

    fileprivate func touched(_ input: ObservedInput) { onInput?(input) }
    fileprivate func touchBegan() { onTouchBegan?() }

    nonisolated func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: Any], body["type"] as? String == "key",
              let name = body["key"] as? String, (body["trusted"] as? Bool) == true else { return }
        Task { @MainActor in self.onInput?(.key(name)) }
    }

    /// Injected into every frame. The top frame turns a position into events at the element there; when that element
    /// is a frame of another site, the position is handed to the script inside it with `postMessage`.
    private static let script = #"""
    (() => {
      if (window.__localAIPlay) return;
      const token = "__TOKEN__";
      const sleep = ms => new Promise(r => setTimeout(r, ms));
      let id = 1;
      function fire(type, x, y, target, pointerId) {
        const common = { bubbles: true, cancelable: true, composed: true, clientX: x, clientY: y, screenX: x, screenY: y,
          view: window, button: 0, buttons: type.endsWith("up") || type.endsWith("end") ? 0 : 1 };
        try {
          if (type.startsWith("pointer")) {
            target.dispatchEvent(new PointerEvent(type, { ...common, pointerId, pointerType: "touch", isPrimary: true,
              width: 20, height: 20, pressure: type === "pointerup" ? 0 : 0.5 }));
          } else if (type.startsWith("touch")) {
            const touch = new Touch({ identifier: pointerId, target, clientX: x, clientY: y, screenX: x, screenY: y,
              pageX: x + scrollX, pageY: y + scrollY, radiusX: 10, radiusY: 10, force: 0.5 });
            const list = type === "touchend" ? [] : [touch];
            target.dispatchEvent(new TouchEvent(type, { ...common, touches: list, targetTouches: list, changedTouches: [touch] }));
          } else {
            target.dispatchEvent(new MouseEvent(type, common));
          }
        } catch (e) {}
      }
      function locate(fx, fy) {
        const x = fx * innerWidth, y = fy * innerHeight;
        const target = document.elementFromPoint(x, y) || document.body || document.documentElement;
        if (target && (target.tagName === "IFRAME" || target.tagName === "FRAME") && target.contentWindow) {
          return { frame: target.contentWindow, box: target.getBoundingClientRect() };
        }
        return { x, y, target };
      }
      async function stroke(points, duration) {
        const first = locate(points[0][0], points[0][1]);
        if (first.frame) {
          // The whole stroke goes to the frame where it starts, in that frame's own fractions.
          const box = first.box;
          const inner = points.map(p => [(p[0] * innerWidth - box.left) / box.width, (p[1] * innerHeight - box.top) / box.height]);
          first.frame.postMessage({ localAIPlay: token, points: inner, duration }, "*");
          return sleep(duration + 30);
        }
        const pointerId = id++, target = first.target;
        const at = p => [p[0] * innerWidth, p[1] * innerHeight];
        let [x, y] = at(points[0]);
        fire("pointerdown", x, y, target, pointerId); fire("touchstart", x, y, target, pointerId); fire("mousedown", x, y, target, pointerId);
        const steps = Math.max(1, Math.round(duration / 16));
        for (let i = 1; i <= steps && points.length > 1; i++) {
          await sleep(duration / steps);
          const t = i / steps, a = points[0], b = points[points.length - 1];
          [x, y] = at([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
          fire("pointermove", x, y, target, pointerId); fire("touchmove", x, y, target, pointerId); fire("mousemove", x, y, target, pointerId);
        }
        if (points.length === 1) await sleep(duration);
        fire("pointerup", x, y, target, pointerId); fire("touchend", x, y, target, pointerId); fire("mouseup", x, y, target, pointerId);
        if (points.length === 1) fire("click", x, y, target, pointerId);
      }
      function key(name) {
        const code = name.length === 1 ? (name === " " ? "Space" : "Key" + name.toUpperCase()) : name;
        const keyCode = { ArrowLeft: 37, ArrowUp: 38, ArrowRight: 39, ArrowDown: 40, Enter: 13, " ": 32, Escape: 27 }[name]
          || (name.length === 1 ? name.toUpperCase().charCodeAt(0) : 0);
        // One event at the focused element: it bubbles to the document and the window, where games listen.
        const target = document.activeElement || document.body || document.documentElement;
        for (const type of ["keydown", "keyup"]) {
          try { target.dispatchEvent(new KeyboardEvent(type, { key: name, code, keyCode, which: keyCode, bubbles: true, cancelable: true })); } catch (e) {}
        }
        for (const frame of document.querySelectorAll("iframe, frame")) {
          try { frame.contentWindow.postMessage({ localAIPlay: token, key: name }, "*"); } catch (e) {}
        }
      }
      addEventListener("message", e => {
        const d = e.data;
        if (!d || d.localAIPlay !== token) return;
        if (d.key) key(d.key); else stroke(d.points, d.duration);
      });
      addEventListener("keydown", e => {
        try { webkit.messageHandlers.localAIPlay.postMessage({ type: "key", key: e.key, trusted: e.isTrusted }); } catch (err) {}
      }, true);
      window.__localAIPlay = {
        tap: (x, y, ms) => stroke([[x, y]], ms),
        // Short, so that steering games get their next decision sooner; still 5 moves of one frame each.
        swipe: (x1, y1, x2, y2) => stroke([[x1, y1], [x2, y2]], 80),
        key: async name => key(name)
      };
    })();
    """#
}

/// Sees every touch on the web view without taking it from the page.
private final class TouchObserver: UIGestureRecognizer, UIGestureRecognizerDelegate {
    weak var page: PlayPage?
    private var start: (point: CGPoint, time: TimeInterval)?

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent) {
        guard start == nil, let touch = touches.first, let view else { return }
        start = (touch.location(in: view), touch.timestamp)
        page?.touchBegan()
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent) {
        if let start, let touch = touches.first, let view, view.bounds.width > 0, view.bounds.height > 0 {
            let end = touch.location(in: view), size = view.bounds.size
            let input = ObservedInput.touch(
                fromX: start.point.x / size.width, fromY: start.point.y / size.height,
                toX: end.x / size.width, toY: end.y / size.height, milliseconds: (touch.timestamp - start.time) * 1000
            )
            page?.touched(input)
        }
        finish()
    }

    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent) { finish() }

    private func finish() {
        start = nil
        state = .failed
    }

    override func reset() { start = nil }

    func gestureRecognizer(_ gesture: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool {
        true
    }
}

private final class WeakMessageHandler: NSObject, WKScriptMessageHandler {
    weak var target: WKScriptMessageHandler?

    init(_ target: WKScriptMessageHandler) { self.target = target }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        target?.userContentController(controller, didReceive: message)
    }
}

struct PlayWebView: UIViewRepresentable {
    let page: PlayPage

    func makeUIView(context: Context) -> WKWebView { page.webView }
    func updateUIView(_ view: WKWebView, context: Context) {}
}
