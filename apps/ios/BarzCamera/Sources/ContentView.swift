// The screen: what the camera sees or the photo taken, the boxes on it, what barz last did,
// the conversation, and one row to take a photo and to ask.
import AVFoundation
import SwiftUI

/// The camera, live.
struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    final class View: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var preview: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> View {
        let view = View()
        view.preview.session = session
        // The whole frame, as the photo shows it, so a box lies where it will in both.
        view.preview.videoGravity = .resizeAspect
        return view
    }

    func updateUIView(_ view: View, context: Context) {
        if let connection = view.preview.connection, connection.isVideoRotationAngleSupported(90) {
            connection.videoRotationAngle = 90
        }
    }
}

/// Where an image three wide and four tall lies when it is fitted whole into `size`.
func fitted(in size: CGSize, aspect: CGFloat = 3.0 / 4.0) -> CGRect {
    let width = min(size.width, size.height * aspect)
    let height = width / aspect
    return CGRect(x: (size.width - width) / 2, y: (size.height - height) / 2, width: width, height: height)
}

/// Places one box label above (or just inside) its corner, clamped horizontally and vertically
/// inside `frame` using its measured size so long labels or larger text near an edge never clip.
private struct ClampedLabelLayout: Layout {
    let point: CGPoint
    let frame: CGRect

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        proposal.replacingUnspecifiedDimensions()
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard let subview = subviews.first else { return }
        let maxWidth = max(0, frame.width)
        let size = subview.sizeThatFits(ProposedViewSize(width: maxWidth, height: nil))
        let width = min(size.width, maxWidth)
        let height = min(size.height, max(0, frame.height))
        let origin = clampedLabelOrigin(point: point, labelSize: CGSize(width: width, height: height), in: frame)
        subview.place(
            at: CGPoint(x: bounds.minX + origin.x, y: bounds.minY + origin.y),
            anchor: .topLeading,
            proposal: ProposedViewSize(width: width, height: height))
    }
}

/// The boxes, over the image.
struct Boxes: View {
    let drawn: [DrawnBox]
    let followed: [FollowedBox]
    let following: Bool
    /// The picture's width over its height: the boxes lie where the picture does.
    var aspect: CGFloat = 3.0 / 4.0

    var body: some View {
        GeometryReader { geometry in
            let frame = fitted(in: geometry.size, aspect: aspect)
            let place = { (p: CGPoint) in CGPoint(x: frame.minX + p.x * frame.width, y: frame.minY + p.y * frame.height) }
            ZStack(alignment: .topLeading) {
                if following {
                    ForEach(followed) { box in
                        if box.intersectsPicture {
                            let path = Path { path in
                                path.addLines(box.corners.map(place))
                                path.closeSubpath()
                            }
                            switch box.style {
                            case .confirmed:
                                path.stroke(Color.green, lineWidth: 3)
                                label(
                                    box.labelParts, voiceOver: box.voiceOverLabel, identifier: "box.followed",
                                    confirmed: true, at: place(box.corners.first ?? .zero), in: frame)
                            case .estimated:
                                // Dark backing stroke keeps the faded yellow dashes legible on bright scenes.
                                path.stroke(
                                    Color.black.opacity(0.38),
                                    style: StrokeStyle(lineWidth: 3.5, dash: [7, 5]))
                                path.stroke(
                                    Color.yellow.opacity(0.85),
                                    style: StrokeStyle(lineWidth: 2, dash: [7, 5]))
                                label(
                                    box.labelParts, voiceOver: box.voiceOverLabel, identifier: "box.followed",
                                    confirmed: false, at: place(box.corners.first ?? .zero), in: frame)
                            }
                        }
                    }
                } else {
                    ForEach(drawn) { box in
                        let origin = place(box.rect.origin)
                        Rectangle()
                            .stroke(Color.green, lineWidth: 3)
                            .frame(width: box.rect.width * frame.width, height: box.rect.height * frame.height)
                            .offset(x: origin.x, y: origin.y)
                        label(
                            (box.label, nil), voiceOver: box.label.isEmpty ? "box" : box.label,
                            identifier: "box.drawn", confirmed: true, at: origin, in: frame)
                    }
                }
            }
        }
        // A box followed out of the picture is cut at the picture's edge, not drawn over
        // the status bar or the rows below.
        .clipped()
        .allowsHitTesting(false)
    }

    /// A box's name: above its corner where the picture has room, else just inside the box,
    /// clamped within the picture's edges. Estimated labels prioritize the `· estimated` suffix
    /// if the name must truncate.
    private func label(
        _ parts: (name: String, qualifier: String?), voiceOver: String, identifier: String,
        confirmed: Bool, at point: CGPoint, in frame: CGRect
    ) -> some View {
        ClampedLabelLayout(point: point, frame: frame) {
            HStack(spacing: 0) {
                if !parts.name.isEmpty {
                    Text(parts.name)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                if let qualifier = parts.qualifier {
                    Text(qualifier)
                        .lineLimit(1)
                        .layoutPriority(1)
                }
            }
            .font(confirmed ? .caption.bold() : .caption)
            .padding(.horizontal, 4)
            .padding(.vertical, 2)
            // No further than the name itself: a colour as a background otherwise runs on
            // under the status bar when it touches the top of the screen.
            .background(confirmed ? Color.green : Color.black.opacity(0.72), ignoresSafeAreaEdges: [])
            .foregroundStyle(confirmed ? Color.black : Color.yellow.opacity(0.95))
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(voiceOver)
            .accessibilityIdentifier(identifier)
        }
    }
}

struct ContentView: View {
    @State private var model = AppModel()
    @State private var draft = ""
    @State private var showingEvents = false
    @State private var chatOpen = true
    @FocusState private var typing: Bool

    var body: some View {
        VStack(spacing: 0) {
            ZStack {
                Color.black
                switch model.phase {
                case .loading:
                    // Each model as barz says it loads, and how long it took.
                    VStack(alignment: .leading, spacing: 14) {
                        ForEach(model.loads) { step in
                            HStack(spacing: 12) {
                                if let seconds = step.seconds {
                                    Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                                    Text("\(step.model) on the \(step.device)")
                                    Spacer()
                                    Text(String(format: "%.1f s", seconds)).monospacedDigit()
                                } else {
                                    ProgressView().tint(.white)
                                    Text("Loading the \(step.model) on the \(step.device)")
                                    Spacer()
                                }
                            }
                        }
                    }
                    .foregroundStyle(.white)
                    .padding(32)
                case .failed(let why):
                    Text(why).foregroundStyle(.white).padding()
                case .live, .following:
                    if model.isStandIn {
                        if let frame = model.standInFrame {
                            Image(decorative: frame, scale: 1).resizable().aspectRatio(contentMode: .fit)
                        }
                    } else {
                        CameraPreview(session: model.camera.session)
                    }
                case .photo:
                    if let photo = model.photo {
                        Image(decorative: photo, scale: 1).resizable().aspectRatio(contentMode: .fit)
                    }
                }
                Boxes(
                    drawn: model.boxes, followed: model.followed, following: model.phase == .following,
                    aspect: pictureAspect)
            }
            .frame(maxHeight: .infinity)
            // A tap on the picture puts the keyboard away.
            .contentShape(Rectangle())
            .onTapGesture { typing = false }
            .overlay(alignment: .topTrailing) { pictureButtons }

            // What barz is doing, from its newest event; every event behind the button.
            HStack(spacing: 8) {
                if model.working { ProgressView().controlSize(.small) }
                Text(model.activity)
                    .font(.footnote)
                    .lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
                // The model's two speeds, from barz's last timed round.
                if let read = model.prefillPerSecond, let write = model.decodePerSecond {
                    VStack(alignment: .trailing, spacing: 0) {
                        Text(String(format: "read %.0f/s", read))
                        Text(String(format: "write %.0f/s", write))
                    }
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .accessibilityLabel(
                        String(format: "Reading %.0f inputs a second, writing %.0f tokens a second", read, write))
                }
                // Thinking, on or off: the brain is filled while it is on.
                Button {
                    model.setThinking(!model.thinking)
                } label: {
                    Image(systemName: model.thinking ? "brain.fill" : "brain")
                        .foregroundStyle(model.thinking ? Color.accentColor : Color.secondary)
                }
                .disabled(model.busy || model.phase == .loading)
                .accessibilityLabel(model.thinking ? "Thinking is on. Turn it off." : "Thinking is off. Turn it on.")
                Button {
                    typing = false
                    showingEvents = true
                } label: {
                    Label("\(model.log.total)", systemImage: "list.bullet.rectangle")
                        .font(.footnote.monospacedDigit())
                }
                .accessibilityLabel("Every event, \(model.log.total) so far")
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(Color.white.opacity(0.06))

            if !hasPhoto {
                // The camera alone: the conversation comes with the photo.
            } else if chatOpen {
                ScrollViewReader { scroll in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 8) {
                            ForEach(model.chat) { line in
                                row(line).id(line.id)
                            }
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                    }
                    // While the keyboard is up the picture has little room: the conversation
                    // keeps one bubble's height, and none before anything is said.
                    .frame(height: typing ? (model.chat.isEmpty ? 0 : 56) : 230)
                    // Dragging the conversation down takes the keyboard with it.
                    .scrollDismissesKeyboard(.interactively)
                    .onChange(of: model.chat.last?.text) {
                        if let last = model.chat.last { scroll.scrollTo(last.id, anchor: .bottom) }
                    }
                    // Made shorter or taller, it still ends at the last thing said.
                    .onChange(of: typing) {
                        if let last = model.chat.last { scroll.scrollTo(last.id, anchor: .bottom) }
                    }
                }
            } else if let last = model.chat.last(where: { $0.who == .model || $0.who == .user || $0.who == .problem }) {
                // Folded away, to leave the picture the screen: any problem stays visible in
                // red, else the last thing said, and a tap brings the conversation back.
                VStack(alignment: .leading, spacing: 4) {
                    if let problem = model.chat.last(where: { $0.who == .problem }) {
                        Label(problem.text, systemImage: "exclamationmark.triangle")
                            .font(.caption)
                            .foregroundStyle(.red)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 12)
                            .padding(.top, 6)
                            .accessibilityIdentifier("chat.problem")
                    }
                    Button {
                        chatOpen = true
                    } label: {
                        HStack {
                            Text(last.text).lineLimit(1).font(.footnote).foregroundStyle(.secondary)
                            Spacer()
                            Image(systemName: "chevron.up").font(.footnote)
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                    }
                    .accessibilityLabel("Show the conversation")
                }
            }

            HStack(spacing: 10) {
                // Always the camera: it takes the photo when the camera is showing, and
                // brings the camera back when a photo is.
                Button(action: cameraButton) {
                    Image(systemName: model.phase == .photo ? "camera.circle" : "camera.circle.fill")
                        .font(.system(size: 40))
                }
                .disabled(!canPhotograph)
                .accessibilityLabel(model.phase == .photo ? "A new photo" : "Take the photo")

                // Nothing to ask about until there is a photo: then the field, and the
                // conversation above it. No button to send: the keyboard's own Send key does.
                if hasPhoto {
                    TextField("Ask about the photo", text: $draft)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 9)
                        .background(Color.white.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
                        .foregroundStyle(.white)
                        .tint(.white)
                        .focused($typing)
                        .submitLabel(.send)
                        .onSubmit(send)
                    // Beside the field while typing: a way to put the keyboard away. (It was
                    // a bar on the keyboard itself, which the screen did not make room for:
                    // the bar lay over the field and the last line above it.)
                    if typing {
                        Button {
                            typing = false
                        } label: {
                            Image(systemName: "keyboard.chevron.compact.down").font(.title3)
                        }
                        .accessibilityLabel("Hide the keyboard")
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: hasPhoto ? .leading : .center)
            .padding(12)
        }
        .sheet(isPresented: $showingEvents) {
            NavigationStack {
                EventList(log: model.log)
                    .navigationTitle("What barz did")
                    .navigationBarTitleDisplayMode(.inline)
                    .toolbar {
                        ToolbarItem(placement: .confirmationAction) { Button("Done") { showingEvents = false } }
                    }
            }
            .presentationDetents([.medium, .large])
        }
        .onAppear { model.start() }
        // Once the boxes are being followed the picture is what matters: the keyboard goes
        // and the conversation folds. Typing, or a tap on it, brings it back.
        .onChange(of: model.phase) {
            if model.phase == .following {
                typing = false
                withAnimation { chatOpen = false }
            } else if model.phase == .photo {
                withAnimation { chatOpen = true }
            }
        }
        .onChange(of: typing) {
            if typing { withAnimation { chatOpen = true } }
        }
        .background(Color(red: 0.07, green: 0.08, blue: 0.10))
        // A camera's screen: dark, so the picture is the brightest thing on it.
        .preferredColorScheme(.dark)
    }

    /// The shape of what is showing: the photo's own while it shows, the stand-in frame's
    /// when `--photo` is active, else the camera's frame, three wide and four tall.
    private var pictureAspect: CGFloat {
        if model.phase == .photo, let photo = model.photo, photo.height > 0 {
            return CGFloat(photo.width) / CGFloat(photo.height)
        }
        if model.isStandIn, let frame = model.standInFrame, frame.height > 0 {
            return CGFloat(frame.width) / CGFloat(frame.height)
        }
        return 3.0 / 4.0
    }

    /// Whether there is a photo to talk about.
    private var hasPhoto: Bool { model.phase == .photo || model.phase == .following }

    /// A photo can be taken or replaced whenever the models are loaded and no turn is running.
    private var canPhotograph: Bool {
        !model.busy && (model.phase == .live || model.phase == .photo || model.phase == .following)
    }

    /// Over the picture's corner, once there is a photo: a new one, and an end to following.
    @ViewBuilder
    private var pictureButtons: some View {
        if model.phase == .photo || model.phase == .following {
            VStack(alignment: .trailing, spacing: 8) {
                Button(action: newPhoto) {
                    Label("New photo", systemImage: "camera")
                }
                .disabled(!canPhotograph)
                if model.canStepStandIn {
                    Button(action: model.stepStandInFrame) {
                        Label("Next frame", systemImage: "forward.frame")
                    }
                    .disabled(!model.hasMoreStandInFrames || model.steppingStandIn)
                    .accessibilityValue("\(model.standInStep + 1) of \(model.camera.standInCount)")
                }
                if model.phase == .following {
                    Button(action: model.stopFollowing) {
                        Label("Stop tracking", systemImage: "stop.circle")
                    }
                }
            }
            .font(.subheadline.weight(.semibold))
            .buttonStyle(.borderedProminent)
            .buttonBorderShape(.capsule)
            .tint(.black.opacity(0.6))
            .padding(10)
        }
    }

    private func cameraButton() {
        typing = false
        // The camera is showing live and while following: its frame is the photo.
        if model.phase == .photo { model.retake() } else { model.shutter() }
    }

    /// From the corner: straight to the camera, ready for the next photo.
    private func newPhoto() {
        typing = false
        model.retake()
    }

    private func send() {
        let text = draft.trimmingCharacters(in: .whitespaces)
        guard !text.isEmpty else { return }
        // What was typed is kept until it is taken: a message barz cannot take now stays in
        // the field, and the line above says why.
        guard model.send(text) else { return }
        draft = ""
        typing = false
    }

    /// One line of the conversation: what the user said and what the model answered as
    /// bubbles on their own sides; its thinking and its tool calls set apart, smaller, so the
    /// answer is what the eye finds.
    @ViewBuilder
    private func row(_ line: ChatLine) -> some View {
        switch line.who {
        case .user:
            Text(line.text)
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(Color.accentColor, in: RoundedRectangle(cornerRadius: 16))
                .foregroundStyle(.white)
                .frame(maxWidth: .infinity, alignment: .trailing)
                .padding(.leading, 48)
        case .model:
            Text(marked(line.text))
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(Color(.secondarySystemBackground), in: RoundedRectangle(cornerRadius: 16))
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.trailing, 48)
        case .thought:
            Thought(text: line.text)
        case .tool:
            Label(line.text, systemImage: "wrench.and.screwdriver")
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
                .padding(.horizontal, 10)
                .padding(.vertical, 6)
                .background(Color(.tertiarySystemFill), in: Capsule())
                .frame(maxWidth: .infinity, alignment: .leading)
        case .problem:
            Label(line.text, systemImage: "exclamationmark.triangle")
                .font(.caption)
                .foregroundStyle(.red)
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityIdentifier("chat.problem")
        }
    }
}

/// The model's answer with its Markdown emphasis shown as emphasis: `**two**` in bold, not
/// between asterisks. Only what lies within a line is read; line breaks and list marks stay
/// as written, and text whose marks are not yet closed, as while it streams, stays as it is.
func marked(_ text: String) -> AttributedString {
    let inline = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
    return (try? AttributedString(markdown: text, options: inline)) ?? AttributedString(text)
}

/// The model's thinking: a small box of its own that scrolls, kept at its newest line while
/// it comes, so the conversation around it stays still.
private struct Thought: View {
    let text: String

    var body: some View {
        HStack(alignment: .top, spacing: 6) {
            Image(systemName: "brain").font(.caption).foregroundStyle(.secondary)
            ScrollViewReader { scroll in
                ScrollView {
                    Text(text)
                        .font(.caption.italic())
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .id("thought")
                }
                .frame(maxHeight: 66)
                .onChange(of: text) { scroll.scrollTo("thought", anchor: .bottom) }
            }
        }
        .padding(8)
        .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 10))
        .accessibilityLabel("The model's thinking")
    }
}
