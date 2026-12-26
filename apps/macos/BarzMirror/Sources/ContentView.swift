import SwiftUI

struct ContentView: View {
    @ObservedObject var controller: MirrorController
    @State private var showAbout = false
    @State private var showChat = false
    @State private var chatDraft = ""

    private var viewModeBinding: Binding<MirrorViewMode> {
        Binding(
            get: { controller.program.viewMode },
            set: { controller.setViewMode($0) }
        )
    }

    private var blendBinding: Binding<Float> {
        Binding(
            get: { controller.program.blend },
            set: { controller.setBlend($0) }
        )
    }

    private var smoothingBinding: Binding<Bool> {
        Binding(
            get: { controller.program.smoothing },
            set: { controller.setSmoothing($0) }
        )
    }

    private var trailsEnabledBinding: Binding<Bool> {
        Binding(
            get: { controller.program.trailsEnabled },
            set: { controller.setTrailsEnabled($0) }
        )
    }

    private var trailsTintBinding: Binding<MirrorTintKind> {
        Binding(
            get: { controller.program.trailsTint },
            set: { controller.setTrailsTint($0) }
        )
    }

    private var trailsHalfLifeBinding: Binding<Float> {
        Binding(
            get: { controller.program.trailsHalfLifeS },
            set: { controller.setTrailsHalfLife($0) }
        )
    }

    private var particlesEnabledBinding: Binding<Bool> {
        Binding(
            get: { controller.program.particlesEnabled },
            set: { controller.setParticlesEnabled($0) }
        )
    }

    private var particlesTintBinding: Binding<MirrorTintKind> {
        Binding(
            get: { controller.program.particlesTint },
            set: { controller.setParticlesTint($0) }
        )
    }

    private var particleDetailPullBinding: Binding<Float> {
        Binding(
            get: { controller.program.particleDetailPull },
            set: { controller.setParticleDetailPull($0) }
        )
    }

    private var particleMotionCarryBinding: Binding<Float> {
        Binding(
            get: { controller.program.particleMotionCarry },
            set: { controller.setParticleMotionCarry($0) }
        )
    }

    private var describeModelBinding: Binding<MirrorDescribeModel> {
        Binding(
            get: { controller.describeModel },
            set: { controller.setDescribeModel($0) }
        )
    }

    var body: some View {
        ZStack {
            Color(red: 0.06, green: 0.06, blue: 0.07).ignoresSafeArea()

            switch controller.phase {
            case .running:
                liveMirrorView
            case .loadingWeights:
                statusCard(
                    title: "Loading DINOv3 ViT-S/16…",
                    detail: controller.weightsPath ?? "Preparing MLX weights locally."
                ) {
                    ProgressView().controlSize(.large)
                }
            case .missingWeights(let searched):
                missingWeightsCard(searched: searched)
            case .weightsError(let message):
                statusCard(title: "Could Not Load Weights", detail: message) {
                    Button("Choose Weights Folder…") {
                        controller.chooseWeightsFolder()
                    }
                    .buttonStyle(.borderedProminent)
                }
            case .requestingCamera:
                statusCard(
                    title: "Requesting Camera Access",
                    detail: "Barz Mirror processes live frames locally on this Mac and never records or uploads anything."
                ) {
                    ProgressView()
                }
            case .cameraDenied:
                statusCard(
                    title: "Camera Permission Needed",
                    detail: "Allow camera access for Barz Mirror in System Settings → Privacy & Security → Camera. Processing stays completely local and nothing is recorded."
                ) {
                    HStack(spacing: 12) {
                        Button("Open System Settings") {
                            controller.openCameraSettings()
                        }
                        .buttonStyle(.borderedProminent)
                        Button("Retry") {
                            controller.requestCameraAndStart()
                        }
                        .buttonStyle(.bordered)
                    }
                }
            case .cameraError(let message):
                statusCard(title: "Camera Unavailable", detail: message) {
                    Button("Retry") {
                        controller.requestCameraAndStart()
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
        }
        .frame(minWidth: 760, minHeight: 520)
        .onAppear {
            controller.start()
        }
        .onDisappear {
            controller.stop()
        }
    }

    private var liveMirrorView: some View {
        HStack(spacing: 0) {
            ZStack(alignment: .topLeading) {
                if let renderer = controller.renderer {
                    MirrorMetalView(renderer: renderer) { x, y, w, h in
                        controller.handleClick(viewX: x, viewY: y, viewWidth: w, viewHeight: h)
                    }
                    .ignoresSafeArea()
                }

                // Unobtrusive HUD separating display rate, model time, overlay age, and memory.
                VStack(alignment: .leading, spacing: 3) {
                    Text(String(format: "Display %.0f Hz", controller.hud.displayHz))
                    Text(
                        String(
                            format: "Model %.1f / %.1f ms/img  (%@)",
                            controller.hud.modelP50Ms,
                            controller.hud.modelP95Ms,
                            controller.hud.patchGrid
                        )
                    )
                    Text(
                        String(
                            format: "Overlay age %.1f / %.1f ms  ·  dropped %llu",
                            controller.hud.overlayAgeP50Ms,
                            controller.hud.overlayAgeP95Ms,
                            controller.hud.droppedFrames
                        )
                    )
                    Text(
                        String(
                            format: "Memory %.0f MiB",
                            controller.hud.memoryMiB
                        )
                    )
                    Text(
                        controller.program.statusSummary(
                            reduceMotion: controller.reduceMotion,
                            detailAvailable: controller.liftfeatModelPath != nil,
                            detailError: controller.detailError
                        )
                    )
                        .foregroundColor(.white.opacity(0.95))
                    Text("Built with DINO (Meta DINOv3 License)")
                        .font(.system(size: 10, weight: .regular, design: .default))
                        .foregroundColor(.white.opacity(0.65))
                }
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .foregroundColor(.white.opacity(0.92))
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 8))
                .padding(14)

                VStack(spacing: 8) {
                    Spacer()
                    if (controller.program.trailsEnabled || controller.program.particlesEnabled) && !controller.reduceMotion {
                        effectsSubbar
                    }
                    toolbar
                        .padding(.bottom, 14)
                }
                .frame(maxWidth: .infinity)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            if showChat {
                Divider()
                chatSidePanel
                    .frame(width: 330)
                    .transition(.move(edge: .trailing))
            }
        }
    }

    private var chatSidePanel: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Mirror Chat")
                        .font(.headline)
                    Text("Gemma 4 E2B · controls only (no image sent)")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }
                Spacer()
                Button("New Chat") {
                    controller.newChat()
                }
                .controlSize(.small)
                .disabled(controller.chatMessages.isEmpty && !controller.chatActivity.isBusy)

                if controller.chatModelLoaded {
                    Button("Unload") {
                        controller.unloadChatModel()
                    }
                    .controlSize(.small)
                    .help("Unload Gemma 4 E2B (~3.1 GB) from memory.")
                }

                Button {
                    showChat = false
                } label: {
                    Image(systemName: "xmark")
                }
                .buttonStyle(.borderless)
                .help("Hide Chat panel")
            }

            // Status strip driven strictly by applied Rust program state + Undo/Reset.
            VStack(alignment: .leading, spacing: 6) {
                Text(
                    controller.program.statusSummary(
                        reduceMotion: controller.reduceMotion,
                        detailAvailable: controller.liftfeatModelPath != nil,
                        detailError: controller.detailError
                    )
                )
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                    .foregroundColor(.primary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 8) {
                    Button("Undo") {
                        controller.undoProgram()
                    }
                    .controlSize(.mini)
                    .disabled(!controller.program.canUndo)

                    Button("Reset") {
                        controller.resetProgram()
                    }
                    .controlSize(.mini)

                    Spacer()
                    Text(controller.chatModelLoaded ? "E2B loaded" : "Loads on first Send (~3.1 GB)")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }
            }
            .padding(8)
            .background(.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 8))

            // Click-grounded "What's this?" describer card (Off by default; upfront memory note).
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Text("What's this?")
                        .font(.caption.weight(.semibold))
                    Spacer()
                    Picker("Describer", selection: describeModelBinding) {
                        ForEach(MirrorDescribeModel.allCases) { model in
                            Text(model.pickerLabel).tag(model)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .controlSize(.small)
                    .frame(width: 170)
                }

                HStack(spacing: 6) {
                    Button("What's this?") {
                        controller.describeCurrentClick()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.mini)
                    .disabled(
                        !controller.hasPinnedClickStill
                            || controller.describeModel == .off
                            || controller.describeActivity.isBusy
                    )
                    .help(
                        controller.describeModel == .off
                            ? "Select Gemma 4 12B (~13 GB) or Qwen4 (~22 GB) above to enable click description."
                            : (controller.hasPinnedClickStill
                                ? "Describe the exact clicked object using the pinned still."
                                : "Click an object in the camera view first.")
                    )

                    if controller.describeActivity.isBusy {
                        Button("Cancel") {
                            controller.cancelDescribeRequest()
                        }
                        .controlSize(.mini)
                        .disabled(controller.describeActivity.isCancelling)
                    }

                    if controller.describeModelLoaded {
                        Button("Unload") {
                            controller.unloadDescribeModel()
                        }
                        .controlSize(.mini)
                        .help("Drop \(controller.describeLoadedModel.displayName) weights from GPU memory.")
                    }

                    Spacer()
                    if let closing = controller.describeClosingOldModel, !controller.describeActivity.isBusy {
                        Text("Waiting for \(closing.displayName) to finish and close…")
                            .font(.caption2)
                            .foregroundColor(.orange)
                    } else if controller.describeModel == .off {
                        Text("Off")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                    } else if controller.describeModelLoaded && controller.describeLoadedModel == controller.describeModel {
                        Text("\(controller.describeLoadedModel.displayName) loaded")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                    } else {
                        Text("Loads on first use (~\(controller.describeModel.estimatedMemoryGB) GB)")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                    }
                }

                if controller.describeModel != .off && controller.describeWeightsPath == nil {
                    HStack(spacing: 6) {
                        Text("\(controller.describeModel.displayName) folder not found.")
                            .font(.caption2)
                            .foregroundColor(.orange)
                        Spacer()
                        Button("Choose Folder…") {
                            controller.chooseDescribeWeightsFolder()
                        }
                        .controlSize(.mini)
                    }
                }

                if let err = controller.describeError {
                    Text(err)
                        .font(.caption2)
                        .foregroundColor(.orange)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(8)
            .background(.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 8))

            if controller.chatWeightsPath == nil {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Gemma 4 E2B MLX 4-bit weights not found")
                        .font(.subheadline.weight(.medium))
                    Text("Place config.json, tokenizer.json, and model.safetensors in ~/Library/Application Support/BarzMirror/gemma-4-e2b-it-mlx-4bit, pass --chat-weights, or choose a folder.")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    Button("Choose Chat Model Folder…") {
                        controller.chooseChatWeightsFolder()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                }
                .padding(10)
                .background(.white.opacity(0.05), in: RoundedRectangle(cornerRadius: 8))
            }

            if let err = controller.chatError {
                Text(err)
                    .font(.caption)
                    .foregroundColor(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 8) {
                        if controller.chatMessages.isEmpty {
                            VStack(alignment: .leading, spacing: 6) {
                                Text("Try asking:")
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                                ForEach(
                                    [
                                        "Gold trails",
                                        "Camera with cyan trails",
                                        "Longer trails and magenta particles",
                                        "Undo",
                                        "Reset"
                                    ],
                                    id: \.self
                                ) { prompt in
                                    Button(prompt) {
                                        controller.sendChatMessage(prompt)
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.small)
                                    .disabled(controller.chatWeightsPath == nil || controller.chatActivity.isBusy)
                                }
                            }
                            .padding(.top, 4)
                        }

                        ForEach(controller.chatMessages) { msg in
                            chatBubble(msg)
                                .id(msg.id)
                        }

                        if controller.chatActivity.isBusy {
                            HStack(spacing: 8) {
                                ProgressView()
                                    .controlSize(.small)
                                Text(controller.chatActivity.label)
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                            }
                            .padding(.vertical, 4)
                            .id("chat-busy-row")
                        }
                        if controller.describeActivity.isBusy {
                            HStack(spacing: 8) {
                                ProgressView()
                                    .controlSize(.small)
                                Text(controller.describeActivity.label)
                                    .font(.caption)
                                    .foregroundColor(.secondary)
                            }
                            .padding(.vertical, 4)
                            .id("describe-busy-row")
                        }
                    }
                    .padding(.vertical, 4)
                }
                .onChange(of: controller.chatMessages.count) { _, _ in
                    if let last = controller.chatMessages.last {
                        withAnimation { proxy.scrollTo(last.id, anchor: .bottom) }
                    }
                }
                .onChange(of: controller.chatActivity) { _, act in
                    if act.isBusy {
                        withAnimation { proxy.scrollTo("chat-busy-row", anchor: .bottom) }
                    }
                }
                .onChange(of: controller.describeActivity) { _, act in
                    if act.isBusy {
                        withAnimation { proxy.scrollTo("describe-busy-row", anchor: .bottom) }
                    }
                }
            }
            .frame(maxHeight: .infinity)

            HStack(spacing: 6) {
                TextField("Describe a look or setting…", text: $chatDraft)
                    .textFieldStyle(.roundedBorder)
                    .disabled(controller.chatWeightsPath == nil)
                    .onSubmit {
                        submitChatDraft()
                    }

                if controller.chatActivity.isBusy {
                    Button("Cancel") {
                        controller.cancelChatRequest()
                    }
                    .controlSize(.small)
                    .disabled(controller.chatActivity.isCancelling)
                } else {
                    Button("Send") {
                        submitChatDraft()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .disabled(
                        controller.chatWeightsPath == nil
                            || chatDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    )
                }
            }
        }
        .padding(12)
        .background(Color(red: 0.10, green: 0.10, blue: 0.12))
    }

    private func chatBubble(_ msg: MirrorChatEntry) -> some View {
        VStack(alignment: msg.role == .user ? .trailing : .leading, spacing: 3) {
            if let badge = msg.modelBadge, !badge.isEmpty {
                Text(badge)
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .foregroundColor(.accentColor)
                    .padding(.horizontal, 4)
            }
            Text(msg.text)
                .font(msg.role == .status ? .caption : .callout)
                .foregroundColor(msg.role == .status ? .secondary : .primary)
                .textSelection(.enabled)
                .padding(.horizontal, msg.role == .status ? 4 : 10)
                .padding(.vertical, msg.role == .status ? 2 : 7)
                .background(
                    msg.role == .user
                        ? Color.accentColor.opacity(0.28)
                        : (msg.role == .assistant ? Color.white.opacity(0.09) : Color.clear),
                    in: RoundedRectangle(cornerRadius: 10)
                )
            if let detail = msg.detail, !detail.isEmpty {
                Text(detail)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundColor(.secondary)
                    .padding(.horizontal, 4)
            }
        }
        .frame(maxWidth: .infinity, alignment: msg.role == .user ? .trailing : .leading)
    }

    private func submitChatDraft() {
        // Strict one-request-at-a-time: Return does nothing while busy, preserving the draft.
        guard !controller.chatActivity.isBusy else { return }
        let trimmed = chatDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        chatDraft = ""
        controller.sendChatMessage(trimmed)
    }

    private var effectsSubbar: some View {
        HStack(spacing: 14) {
            if controller.program.trailsEnabled {
                HStack(spacing: 6) {
                    Text("Trail tint")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    Picker("Trail tint", selection: trailsTintBinding) {
                        ForEach(MirrorTintKind.allCases) { tint in
                            Text(tint.label).tag(tint)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .frame(width: 96)

                    Text(String(format: "Decay %.2fs", controller.program.trailsHalfLifeS))
                        .font(.caption)
                        .foregroundColor(.secondary)
                        .monospacedDigit()
                    Slider(value: trailsHalfLifeBinding, in: 0.10...2.0)
                        .frame(width: 90)
                }
            }

            if controller.program.particlesEnabled {
                HStack(spacing: 6) {
                    Text("Particle tint")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    Picker("Particle tint", selection: particlesTintBinding) {
                        ForEach(MirrorTintKind.allCases) { tint in
                            Text(tint.label).tag(tint)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.menu)
                    .frame(width: 96)

                    Text("Detail \(Int((controller.program.particleDetailPull * 100.0).rounded()))%")
                        .font(.caption)
                        .foregroundColor(.secondary)
                        .monospacedDigit()
                    Slider(value: particleDetailPullBinding, in: 0...1)
                        .frame(width: 80)
                        .disabled(controller.liftfeatModelPath == nil)
                        .help(
                            controller.liftfeatModelPath == nil
                                ? "LiftFeat model (liftfeat_480x640.tflite) not found. Launch with --liftfeat <path>."
                                : "Pull particles gently toward LiftFeat fine detail inside the clicked region (0% = off)."
                        )

                    Text("Motion \(Int((controller.program.particleMotionCarry * 100.0).rounded()))%")
                        .font(.caption)
                        .foregroundColor(.secondary)
                        .monospacedDigit()
                    Slider(value: particleMotionCarryBinding, in: 0...1)
                        .frame(width: 80)
                        .disabled(controller.liftfeatModelPath == nil)
                        .help(
                            controller.liftfeatModelPath == nil
                                ? "LiftFeat model (liftfeat_480x640.tflite) not found. Launch with --liftfeat <path>."
                                : "Carry particles with LiftFeat in-region motion between frames (0% = off)."
                        )
                    if let err = controller.detailError {
                        Text("LiftFeat error")
                            .font(.caption2)
                            .foregroundColor(.orange)
                            .help(err)
                        Button("Retry") {
                            controller.retryDetailModel()
                        }
                        .controlSize(.mini)
                    } else if controller.liftfeatModelPath == nil {
                        Text("unavailable")
                            .font(.caption2)
                            .foregroundColor(.secondary)
                            .help("LiftFeat model (liftfeat_480x640.tflite) not found. Launch with --liftfeat <path>.")
                    }
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 6)
        .background(.ultraThinMaterial, in: Capsule())
    }

    private var toolbar: some View {
        HStack(spacing: 10) {
            Picker("Mode", selection: viewModeBinding) {
                ForEach(MirrorViewMode.allCases) { mode in
                    Text(mode.label).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 210)

            if controller.program.viewMode == .overlay {
                HStack(spacing: 6) {
                    Text("Blend")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    Slider(value: blendBinding, in: 0...1)
                        .frame(width: 84)
                }
            }

            Toggle("Smooth (0.4)", isOn: smoothingBinding)
                .toggleStyle(.checkbox)
                .font(.caption)
                .help("Temporal EMA smoothing (off by default for lowest lag).")

            Toggle("Trails", isOn: trailsEnabledBinding)
                .toggleStyle(.checkbox)
                .font(.caption)
                .disabled(controller.reduceMotion)
                .help(
                    controller.reduceMotion
                        ? "Paused while System Settings → Accessibility → Reduce Motion is enabled."
                        : "Fading afterglow driven by selected region similarity (or feature change when unselected)."
                )

            Toggle("Particles", isOn: particlesEnabledBinding)
                .toggleStyle(.checkbox)
                .font(.caption)
                .disabled(controller.reduceMotion)
                .help(
                    controller.reduceMotion
                        ? "Paused while System Settings → Accessibility → Reduce Motion is enabled."
                        : "Region-attracted particles over the clicked region (active only after a click; disperses when the region leaves)."
                )

            Button("Undo") {
                controller.undoProgram()
            }
            .keyboardShortcut("z", modifiers: [.command])
            .disabled(!controller.program.canUndo)
            .controlSize(.small)
            .help("Undo the last visualization or click change (⌘Z).")

            Button("Reset") {
                controller.resetProgram()
            }
            .controlSize(.small)
            .help("Reset all visual settings and clear click (undoable).")

            Button("Reset Colours") {
                controller.resetColours()
            }
            .keyboardShortcut("r", modifiers: [])
            .controlSize(.small)

            Button("Clear Click") {
                controller.clearSelection()
            }
            .keyboardShortcut(.escape, modifiers: [])
            .disabled(controller.program.targetKind == .none)
            .controlSize(.small)

            if controller.hasPinnedClickStill {
                Button("What's this?") {
                    showChat = true
                    controller.describeCurrentClick()
                }
                .controlSize(.small)
                .disabled(controller.describeActivity.isBusy)
                .help(
                    controller.describeModel == .off
                        ? "Open Chat panel and choose Gemma 4 12B (~13 GB) or Qwen4 (~22 GB) to describe the clicked point."
                        : "Ask \(controller.describeModel.displayName) what is under the clicked point."
                )
            }

            Button(showChat ? "Hide Chat" : "Chat") {
                showChat.toggle()
            }
            .controlSize(.small)
            .help("Toggle the optional Gemma 4 E2B controls chat panel (loads model on first Send).")

            Button {
                showAbout.toggle()
            } label: {
                Image(systemName: "info.circle")
            }
            .buttonStyle(.borderless)
            .popover(isPresented: $showAbout) {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Barz Mirror")
                        .font(.headline)
                    Text("Built with DINO (DINOv3 ViT-S/16, Meta DINOv3 License).")
                        .font(.caption)
                    Text("Click any point in the picture to highlight patches with similar visual features as you move. Turn on Trails (with tint and decay controls) for a fading wake, or Particles to swarm over a clicked region. Press ⌘Z to undo, R to refit colours, Esc to clear.")
                        .font(.caption)
                        .foregroundColor(.secondary)
                    Text("All inference runs locally on this Mac. No video or images are recorded or sent anywhere.")
                        .font(.caption)
                        .foregroundColor(.secondary)
                }
                .padding(14)
                .frame(width: 320)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(.ultraThinMaterial, in: Capsule())
    }

    private func missingWeightsCard(searched: [String]) -> some View {
        statusCard(
            title: "DINOv3 ViT-S/16 Weights Required",
            detail: "Barz Mirror runs facebook/dinov3-vits16-pretrain-lvd1689m locally (subject to Meta's DINOv3 License; Built with DINO). Place config.json, preprocessor_config.json, and model.safetensors in ~/Library/Application Support/BarzMirror/dinov3-vits16 or choose a local folder."
        ) {
            VStack(spacing: 10) {
                Button("Choose Weights Folder…") {
                    controller.chooseWeightsFolder()
                }
                .buttonStyle(.borderedProminent)

                if !searched.isEmpty {
                    Text("Checked: " + searched.joined(separator: ", "))
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundColor(.secondary)
                        .multilineTextAlignment(.center)
                }
            }
        }
    }

    private func statusCard<Actions: View>(
        title: String,
        detail: String,
        @ViewBuilder actions: () -> Actions
    ) -> some View {
        VStack(spacing: 14) {
            Text(title)
                .font(.title2.weight(.semibold))
                .foregroundColor(.white)
            Text(detail)
                .font(.body)
                .foregroundColor(.white.opacity(0.78))
                .multilineTextAlignment(.center)
                .frame(maxWidth: 480)
            actions()
        }
        .padding(28)
        .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 16))
        .padding(24)
    }
}
