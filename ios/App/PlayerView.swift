import GameController
import SwiftUI

struct PlayerView: View {
    let game: Game
    @StateObject private var session: EmulatorSession
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var phase
    @AppStorage("smoothScaling") private var smooth = false
    @AppStorage("swapFaceButtons") private var swapFaceButtons = false
    @AppStorage("alwaysShowControls") private var alwaysShowControls = false
    @State private var showingMenu = false
    @State private var typed = ""

    init(game: Game) {
        self.game = game
        _session = StateObject(wrappedValue: EmulatorSession(game: game))
    }

    var body: some View {
        ZStack(alignment: .top) {
            Color.black.ignoresSafeArea()
            PlayerSurface(session: session, smooth: smooth, swapFaceButtons: swapFaceButtons, alwaysShowControls: alwaysShowControls).ignoresSafeArea()
            Button { showingMenu = true } label: {
                Image(systemName: "pause.fill").font(.footnote).padding(10).background(.ultraThinMaterial, in: Circle())
            }
            .accessibilityLabel("Pause")
            .padding(.top, 6)
            if session.state != .running { ended }
        }
        .statusBarHidden()
        .persistentSystemOverlays(.hidden)
        .confirmationDialog(game.title, isPresented: $showingMenu, titleVisibility: .visible) {
            Button("Quit game", role: .destructive) { close() }
            Button("Keep playing", role: .cancel) {}
        }
        .alert(questionTitle, isPresented: Binding(get: { session.question != nil }, set: { _ in }), presenting: session.question) { question in
            Group {
                if question.isPassword { SecureField(question.hint, text: $typed) } else { TextField(question.hint, text: $typed) }
            }
            .keyboardType(question.isNumber ? .numbersAndPunctuation : .default)
            Button("OK") { session.answer(typed) }
            Button("Cancel", role: .cancel) { session.answer(nil) }
        } message: { Text($0.message) }
        .onChange(of: session.question) { if let question = $0 { typed = question.text } }
        .onChange(of: showingMenu) { session.setPaused($0 || phase != .active) }
        .onChange(of: phase) { session.setPaused($0 != .active || showingMenu) }
        .onAppear { UIApplication.shared.isIdleTimerDisabled = true }
        .onDisappear { UIApplication.shared.isIdleTimerDisabled = false; session.stop() }
        .onChange(of: session.state) { if $0 == .finished { close() } }
    }

    private var questionTitle: String {
        let title = session.question?.title ?? ""
        return title.isEmpty ? "Enter text" : title
    }
    private func close() { session.stop(); dismiss() }

    @ViewBuilder private var ended: some View {
        if case .failed(let message) = session.state {
            VStack(spacing: 12) {
                Image(systemName: "exclamationmark.triangle").font(.largeTitle)
                Text("\(game.title) stopped").font(.headline)
                Text(message).font(.subheadline).foregroundStyle(.secondary)
                Button("Back to library") { close() }.buttonStyle(.borderedProminent)
            }
            .multilineTextAlignment(.center)
            .padding(24)
            .frame(maxWidth: 420)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 20))
            .padding()
            .frame(maxHeight: .infinity)
        }
    }
}

private struct PlayerSurface: UIViewRepresentable {
    let session: EmulatorSession
    let smooth: Bool
    let swapFaceButtons: Bool
    let alwaysShowControls: Bool

    func makeUIView(context: Context) -> PlayerContainer { PlayerContainer(session: session) }
    func updateUIView(_ view: PlayerContainer, context: Context) {
        view.screen.smooth = smooth
        view.swapFaceButtons = swapFaceButtons
        view.alwaysShowControls = alwaysShowControls
    }
}

/// Lays out the picture and the controls, and merges touch and controller input.
final class PlayerContainer: UIView {
    let screen: ScreenView
    var swapFaceButtons = false
    var alwaysShowControls = false { didSet { if alwaysShowControls != oldValue { pickController() } } }
    private let controls = ControlsView()
    private let session: EmulatorSession
    private var pad = ControlsView.Output(), touches: [EmuTouch] = []
    private var controller: GCController?
    private var observers: [NSObjectProtocol] = []

    init(session: EmulatorSession) {
        self.session = session
        screen = ScreenView(session: session)
        super.init(frame: .zero)
        addSubview(screen)
        addSubview(controls)
        controls.onChange = { [weak self] in self?.pad = $0; self?.send() }
        screen.onTouches = { [weak self] in self?.touches = $0; self?.send() }
        for name in [Notification.Name.GCControllerDidConnect, .GCControllerDidDisconnect] {
            observers.append(NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in self?.pickController() })
        }
        pickController()
    }
    required init?(coder: NSCoder) { nil }
    deinit { observers.forEach(NotificationCenter.default.removeObserver) }

    override func layoutSubviews() {
        super.layoutSubviews()
        controls.frame = bounds
        if ControlsView.isLandscape(bounds.size) || controls.isHidden { screen.frame = bounds; return }
        let area = bounds.inset(by: safeAreaInsets)
        screen.frame = CGRect(x: area.minX, y: area.minY + 50, width: area.width, height: min(area.width * 9 / 16, area.height * 0.45))
    }
    override func safeAreaInsetsDidChange() { super.safeAreaInsetsDidChange(); setNeedsLayout() }

    private func pickController() {
        controller?.extendedGamepad?.valueChangedHandler = nil
        controller = GCController.controllers().first { $0.extendedGamepad != nil }
        controller?.extendedGamepad?.valueChangedHandler = { [weak self] _, _ in self?.send() }
        controls.isHidden = controller != nil && !alwaysShowControls
        if !controls.isHidden { controls.setNeedsLayout() }
        setNeedsLayout()
        send()
    }

    private func send() {
        var input = EmuInput()
        var buttons = controls.isHidden ? 0 : pad.buttons
        var left = controls.isHidden ? .zero : pad.left, right = controls.isHidden ? .zero : pad.right
        if let g = controller?.extendedGamepad {
            func set(_ button: GCControllerButtonInput?, _ mask: Int) { if button?.isPressed == true { buttons |= UInt32(mask) } }
            set(g.buttonB, swapFaceButtons ? EMU_B : EMU_A); set(g.buttonA, swapFaceButtons ? EMU_A : EMU_B)
            set(g.buttonY, swapFaceButtons ? EMU_Y : EMU_X); set(g.buttonX, swapFaceButtons ? EMU_X : EMU_Y)
            set(g.dpad.up, EMU_UP); set(g.dpad.down, EMU_DOWN); set(g.dpad.left, EMU_LEFT); set(g.dpad.right, EMU_RIGHT)
            set(g.leftShoulder, EMU_L); set(g.rightShoulder, EMU_R); set(g.leftTrigger, EMU_ZL); set(g.rightTrigger, EMU_ZR)
            set(g.leftThumbstickButton, EMU_LSTICK); set(g.rightThumbstickButton, EMU_RSTICK)
            set(g.buttonMenu, EMU_PLUS); set(g.buttonOptions, EMU_MINUS)
            left = CGPoint(x: CGFloat(g.leftThumbstick.xAxis.value), y: CGFloat(g.leftThumbstick.yAxis.value))
            right = CGPoint(x: CGFloat(g.rightThumbstick.xAxis.value), y: CGFloat(g.rightThumbstick.yAxis.value))
        }
        input.buttons = buttons
        input.lx = Float(left.x); input.ly = Float(left.y); input.rx = Float(right.x); input.ry = Float(right.y)
        let shown = touches.prefix(10)
        input.touch_count = Int32(shown.count)
        withUnsafeMutableBytes(of: &input.touches) { raw in
            let list = raw.bindMemory(to: EmuTouch.self)
            for (i, touch) in shown.enumerated() { list[i] = touch }
        }
        session.send(input)
    }
}
