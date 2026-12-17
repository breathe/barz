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

/// The boxes, over the image.
struct Boxes: View {
    let drawn: [DrawnBox]
    let followed: [FollowedBox]
    let following: Bool

    var body: some View {
        GeometryReader { geometry in
            let frame = fitted(in: geometry.size)
            let place = { (p: CGPoint) in CGPoint(x: frame.minX + p.x * frame.width, y: frame.minY + p.y * frame.height) }
            ZStack(alignment: .topLeading) {
                if following {
                    ForEach(followed) { box in
                        Path { path in
                            path.addLines(box.corners.map(place))
                            path.closeSubpath()
                        }
                        .stroke(box.byItsOwn ? Color.green : Color.yellow, lineWidth: 3)
                        label(box.label, at: place(box.corners.first ?? .zero))
                    }
                } else {
                    ForEach(drawn) { box in
                        let origin = place(box.rect.origin)
                        Rectangle()
                            .stroke(Color.green, lineWidth: 3)
                            .frame(width: box.rect.width * frame.width, height: box.rect.height * frame.height)
                            .offset(x: origin.x, y: origin.y)
                        label(box.label, at: origin)
                    }
                }
            }
        }
        .allowsHitTesting(false)
    }

    private func label(_ text: String, at point: CGPoint) -> some View {
        Text(text)
            .font(.caption.bold())
            .padding(.horizontal, 4)
            .background(Color.green)
            .foregroundStyle(.black)
            .offset(x: point.x, y: max(0, point.y - 18))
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
                    CameraPreview(session: model.camera.session)
                case .photo:
                    if let photo = model.photo {
                        Image(decorative: photo, scale: 1).resizable().aspectRatio(contentMode: .fit)
                    }
                }
                Boxes(drawn: model.boxes, followed: model.followed, following: model.phase == .following)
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
                    // Shorter while the keyboard is up, so the field being typed in and
                    // some of the picture stay on the screen with it.
                    .frame(height: typing ? 120 : 230)
                    // Dragging the conversation down takes the keyboard with it.
                    .scrollDismissesKeyboard(.interactively)
                    .onChange(of: model.chat.last?.text) {
                        if let last = model.chat.last { scroll.scrollTo(last.id, anchor: .bottom) }
                    }
                }
            } else if let last = model.chat.last(where: { $0.who == .model || $0.who == .user }) {
                // Folded away, to leave the picture the screen: the last thing said, and a
                // tap brings the conversation back.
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
            Text(line.text)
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
        }
    }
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
