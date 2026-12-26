// barz's events, as the app shows them: every one barz told, in order, each in a few words.
// The words are made from the event's own fields and nothing else, so what the screen says
// happened is what barz said happened. The lines themselves, as barz wrote them, are in the
// session's record file.
import Foundation
import Observation
import SwiftUI

struct EventRow: Identifiable {
    /// The event's order in the session.
    let id: Int
    let ms: Double
    let name: String
    var summary: String
    /// How many events this row stands for: runs of `text` and of `track_frame` are shown
    /// as one row, with the newest's words.
    var count = 1
}

@Observable
final class EventLog {
    private(set) var rows: [EventRow] = []
    /// Every event told, the ones folded into a row counted.
    private(set) var total = 0

    func add(_ event: BarzEvent) {
        total += 1
        let summary = Self.summary(of: event)
        let pieces = event.name == "text" || event.name == "thinking"
        if let last = rows.indices.last, rows[last].name == event.name, pieces || event.name == "track_frame" {
            rows[last].count += 1
            rows[last].summary = pieces ? rows[last].summary + (event.string("delta") ?? "") : summary
            return
        }
        rows.append(EventRow(id: event.seq, ms: event.ms, name: event.name, summary: summary))
    }

    private static func seconds(_ ms: Double?) -> String { String(format: "%.1f s", (ms ?? 0) / 1000) }
    private static func whole(_ value: Double?) -> Int { Int(value ?? 0) }
    private static func mib(_ bytes: Double?) -> String { String(format: "%.0f MiB", (bytes ?? 0) / 1_048_576) }

    /// An event in a few words, from its own fields.
    static func summary(of event: BarzEvent) -> String {
        switch event.name {
        case "session":
            return "barz \(event.string("barz") ?? "?") on \(event.string("os") ?? "?"), \(whole(event.number("max_positions"))) positions"
        case "loading":
            return "\(event.string("model") ?? "?") on the \(event.string("device") ?? "?")"
        case "loaded":
            return "\(event.string("model") ?? "?") on the \(event.string("device") ?? "?") in \(seconds(event.number("load_ms")))"
        case "turn_start":
            let photo = event.fields["photo"] as? [String: Any]
            let size = photo.map { " with a photo, \($0["width"] ?? "?") by \($0["height"] ?? "?")" } ?? ""
            return "“\(event.string("text") ?? "")”\(size)"
        case "prompt":
            return "round \(whole(event.number("round")) + 1): \(whole(event.number("inputs"))) inputs, \(seconds(event.number("since_turn_ms"))) in"
        case "first_token":
            return "round \(whole(event.number("round")) + 1): \(seconds(event.number("since_turn_ms"))) in"
        case "text", "thinking":
            return event.string("delta") ?? ""
        case "tool_call":
            // The arguments as the model gave them: a string in its quotes, a number bare.
            let arguments = (event.fields["arguments"] as? [String: Any]) ?? [:]
            let said = arguments.keys.sorted().map { key -> String in
                let value = arguments[key]!
                return "\(key): " + ((value as? String).map { "\"\($0)\"" } ?? "\(value)")
            }.joined(separator: ", ")
            return "\(event.string("name") ?? "?")(\(said))"
        case "tool_result":
            let result = (event.fields["result"] as? [String: Any]) ?? [:]
            let said = result.keys.sorted().map { "\($0): \(result[$0]!)" }.joined(separator: ", ")
            return "\(event.string("name") ?? "?") answered \(said)"
        case "round":
            let speed = { (value: Double?, unit: String) in value.map { String(format: "%.0f %@", $0, unit) } ?? "too short to time" }
            return "round \(whole(event.number("round")) + 1): read \(whole(event.number("prefilled"))) inputs (\(speed(event.number("prefill_per_s"), "a second"))), wrote \(whole(event.number("generated"))) tokens (\(speed(event.number("decode_per_s"), "a second")))"
        case "thinking_set":
            return event.flag("on") == true ? "on" : "off"
        case "detect":
            return "asked the model “\(event.string("question") ?? "")”: \(whole(event.number("found"))) found in \(seconds(event.number("detect_ms")))"
        case "context_rebuilt":
            return "\(event.string("reason") ?? "?"): kept \(whole(event.number("kept"))), ran \(whole(event.number("prefilled")))"
        case "turn_end":
            return "\(seconds(event.number("turn_ms"))): wrote \(whole(event.number("generated"))) tokens, ran \(whole(event.number("prefilled"))) inputs, reused \(whole(event.number("kept")))"
        case "boxes":
            let labels = ((event.fields["boxes"] as? [[String: Any]]) ?? []).compactMap { $0["label"] as? String }
            return labels.isEmpty ? "none" : labels.joined(separator: ", ")
        case "tracking":
            if event.flag("on") == true {
                return "on, by \(whole(event.number("keypoints"))) points (\(String(format: "%.0f ms", event.number("network_ms") ?? 0)))"
            }
            return "off: \(event.string("reason") ?? "stopped")"
        case "track_frame":
            let boxes = (event.fields["boxes"] as? [[String: Any]]) ?? []
            let matched = boxes.filter { $0["found"] as? Bool == true && $0["by"] as? String == "own" }.count
            let estimated = boxes.filter { $0["found"] as? Bool == true && $0["by"] as? String != "own" }.count
            let counts =
                estimated > 0
                ? String(format: "%d of %d matched, %d estimated", matched, boxes.count, estimated)
                : String(format: "%d of %d matched", matched, boxes.count)
            return String(
                format: "%@, network %.0f ms, matching %.0f ms", counts,
                event.number("network_ms") ?? 0, event.number("match_ms") ?? 0)
        case "memory":
            let at = event.string("at") ?? "?"
            let detail: String = switch at {
            case "following": " #\(whole(event.number("frame")))"
            case "stopped": " (\(whole(event.number("frames"))) frames)"
            default: ""
            }
            var parts = ["peak \(mib(event.number("peak_bytes")))"]
            if let turnPeak = event.number("turn_peak_bytes") {
                parts.insert("turn peak \(mib(turnPeak))", at: 0)
            }
            if let available = event.number("available_bytes") {
                parts.append("\(mib(available)) left")
            }
            return "\(at)\(detail): \(mib(event.number("now_bytes"))) (\(parts.joined(separator: ", ")))"
        case "error":
            return event.string("message") ?? "something failed"
        default:
            return ""
        }
    }
}

// The file says `rows` of `text` and `thinking` hold the pieces joined, as they read.

/// The events, oldest first, the newest kept in view.
struct EventList: View {
    let log: EventLog

    var body: some View {
        ScrollViewReader { scroll in
            List(log.rows) { row in
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text(row.name.replacingOccurrences(of: "_", with: " "))
                            .font(.caption.monospaced().bold())
                            .foregroundStyle(row.name == "error" ? .red : .primary)
                        if row.count > 1 { Text("×\(row.count)").font(.caption.monospaced()).foregroundStyle(.secondary) }
                        Spacer()
                        Text(String(format: "%.2f s", row.ms / 1000)).font(.caption2.monospaced()).foregroundStyle(.secondary)
                    }
                    if !row.summary.isEmpty {
                        Text(row.summary).font(.caption).foregroundStyle(.secondary)
                    }
                }
                .id(row.id)
            }
            .listStyle(.plain)
            .onChange(of: log.total) {
                if let last = log.rows.last { scroll.scrollTo(last.id, anchor: .bottom) }
            }
        }
    }
}
