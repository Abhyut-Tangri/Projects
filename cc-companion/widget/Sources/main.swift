// CCStatus — menu-bar state indicator for Claude Code.
// Pure consumer of the claude-code-state-detection contract:
// reads ~/.claude/cc-state/state.json, watches the directory for changes.
// No Accessibility, no Input Monitoring — file reads only.

import SwiftUI

struct CCState {
    var state: String = "unknown"
    var attention: Bool = false
    var question: Bool = false
    var sessionId: String = ""
    var cwd: String = ""
    var message: String?
    var updatedAtEpochMs: Int64 = 0
}

final class StateModel: ObservableObject {
    @Published var current = CCState()
    @Published var activeSessionCount = 0
    @Published var now = Date()

    let stateDir: URL
    private var dirSource: DispatchSourceFileSystemObject?
    private var dirFd: CInt = -1
    private var pollTimer: Timer?
    private var lastMtime: Date?

    init() {
        let env = ProcessInfo.processInfo.environment["CC_STATE_DIR"]
        stateDir = env.map { URL(fileURLWithPath: $0) }
            ?? FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent(".claude/cc-state")
        reload()
        watchDirectory()
        // Fallback poll (skill §3) + keeps "time since update" fresh.
        pollTimer = Timer.scheduledTimer(withTimeInterval: 0.4, repeats: true) { [weak self] _ in
            guard let self else { return }
            self.now = Date()
            let url = self.stateDir.appendingPathComponent("state.json")
            let mtime = (try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate]) as? Date
            if mtime != self.lastMtime {
                self.lastMtime = mtime
                self.reload()
            }
        }
    }

    private func watchDirectory() {
        dirFd = open(stateDir.path, O_EVTONLY)
        guard dirFd >= 0 else { return }
        let source = DispatchSource.makeFileSystemObjectSource(
            fileDescriptor: dirFd, eventMask: [.write], queue: .main)
        source.setEventHandler { [weak self] in self?.reload() }
        source.setCancelHandler { [weak self] in
            if let fd = self?.dirFd, fd >= 0 { close(fd) }
        }
        source.resume()
        dirSource = source
    }

    func reload() {
        current = Self.parse(stateDir.appendingPathComponent("state.json"))
        activeSessionCount = countActiveSessions()
    }

    private static func parse(_ url: URL) -> CCState {
        guard let data = try? Data(contentsOf: url),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return CCState() }  // missing/unreadable -> unknown
        var s = CCState()
        s.state = obj["state"] as? String ?? "unknown"
        s.attention = obj["attention"] as? Bool ?? false
        s.question = obj["question"] as? Bool ?? false
        s.sessionId = obj["session_id"] as? String ?? ""
        s.cwd = obj["cwd"] as? String ?? ""
        s.message = obj["message"] as? String
        if let ms = obj["updated_at_epoch_ms"] as? NSNumber {
            s.updatedAtEpochMs = ms.int64Value
        }
        return s
    }

    private func countActiveSessions() -> Int {
        let dir = stateDir.appendingPathComponent("sessions")
        guard let files = try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: nil) else { return 0 }
        return files.filter { $0.pathExtension == "json" }
            .map(Self.parse)
            .filter { $0.state != "ended" && $0.state != "unknown" }
            .count
    }

    // MARK: presentation

    var iconImage: NSImage? {
        let name: String
        switch current.state {
        case "working": name = "cc_working"
        case "waiting_for_input", "error": name = "cc_waiting"
        default: name = "cc_idle"          // idle, ended, unknown
        }
        let path = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".claude/cc-companion/assets/\(name).png").path
        // Uncached on purpose: replacing the PNGs takes effect on next change.
        guard let img = NSImage(contentsOfFile: path), img.size.height > 0
        else { return nil }
        img.size = NSSize(width: img.size.width * (18 / img.size.height), height: 18)
        img.isTemplate = false             // keep the coral, no tinting
        return img
    }

    var label: String {
        switch current.state {
        case "working": return "Working"
        case "waiting_for_input": return "Waiting"
        case "idle": return current.question ? "Answer?" : "Idle"
        case "ended": return "Ended"
        case "error": return "Error"
        default: return "Unknown"
        }
    }

    var timeSinceUpdate: String {
        guard current.updatedAtEpochMs > 0 else { return "never" }
        let updated = Date(timeIntervalSince1970: Double(current.updatedAtEpochMs) / 1000)
        let secs = Int(now.timeIntervalSince(updated))
        if secs < 5 { return "just now" }
        if secs < 60 { return "\(secs)s ago" }
        if secs < 3600 { return "\(secs / 60)m ago" }
        return "\(secs / 3600)h \((secs % 3600) / 60)m ago"
    }

    var cwdBasename: String {
        current.cwd.isEmpty ? "—" : (current.cwd as NSString).lastPathComponent
    }

    // The one intentional cross-tool touch: alarm control shells out to the
    // waker CLI so alarm logic stays inside Tool 1.
    func waker(_ args: [String]) {
        let candidates = [
            ProcessInfo.processInfo.environment["CC_WAKER"],
            FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent(".claude/cc-companion/bin/waker").path,
            stateDir.appendingPathComponent("bin/waker").path,
            "/usr/local/bin/waker",
        ].compactMap { $0 }
        guard let path = candidates.first(where: { FileManager.default.isExecutableFile(atPath: $0) })
        else { return }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/bash")
        p.arguments = [path] + args
        try? p.run()
    }
}

@main
struct CCStatusApp: App {
    @StateObject private var model = StateModel()
    @AppStorage("hideLabel") private var hideLabel = false

    var body: some Scene {
        MenuBarExtra {
            Text("Claude: \(model.label)")
            Text("Project: \(model.cwdBasename)")
            if let message = model.current.message, !message.isEmpty {
                Text(message.count > 80 ? String(message.prefix(80)) + "…" : message)
            }
            Text("Updated \(model.timeSinceUpdate)")
            if model.activeSessionCount > 1 {
                Text("\(model.activeSessionCount) sessions")
            }
            Divider()
            Button("Silence Alarm") { model.waker(["stop"]) }
            Button("Snooze 10 min") { model.waker(["snooze", "10"]) }
            Divider()
            Toggle("Show Label", isOn: Binding(
                get: { !hideLabel }, set: { hideLabel = !$0 }))
            Divider()
            Button("Quit") { NSApplication.shared.terminate(nil) }
        } label: {
            let title = model.activeSessionCount > 1
                ? "\(model.label) (\(model.activeSessionCount))" : model.label
            if let img = model.iconImage {
                Image(nsImage: img)
                if !hideLabel { Text(title) }
            } else {
                // Asset missing: never render a blank item.
                Text(title)
            }
        }
    }
}
