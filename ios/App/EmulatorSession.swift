import AVFoundation
import UIKit

/// Text a program asks the player to type.
struct TextQuestion: Identifiable, Equatable {
    let id: UInt32
    let title, message, hint, text: String
    let isPassword, isNumber: Bool

    init(_ request: UnsafePointer<EmuTextRequest>) {
        func string<T>(_ field: KeyPath<EmuTextRequest, T>) -> String {
            withUnsafeBytes(of: request.pointee[keyPath: field]) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        }
        id = request.pointee.id
        title = string(\.title); message = string(\.message); hint = string(\.hint); text = string(\.text)
        isPassword = request.pointee.password; isNumber = request.pointee.number
    }
}

/// Runs one game on its own thread, from start until it ends or the player closes it.
final class EmulatorSession: ObservableObject {
    enum State: Equatable { case running, finished, failed(String) }
    @Published private(set) var state: State = .running
    @Published private(set) var question: TextQuestion?

    private final class Shared {
        let core: OpaquePointer
        init(_ core: OpaquePointer) { self.core = core }
        deinit { emu_destroy(core) }   // after the thread, audio and screen have all let go
    }
    private var shared: Shared?
    private let condition = NSCondition()
    private var paused = false, stopping = false, asking = false      // guarded by `condition`; `asking` is for the microphone
    private let audio = AVAudioEngine()
    private let motion = MotionInput()
    private let rumble = Rumble()
    private var usesMicrophone = false, listening = false      // main thread
    private var observers: [NSObjectProtocol] = []

    init(game: Game) {
        guard let core = emu_create(Library.sdFolder.path, 512 << 20, { _, text in
            #if DEBUG
            NSLog("%@", String(cString: text))
            #endif
        }, nil) else {
            state = .failed("There isn't enough memory to start. Close some other apps and try again.")
            return
        }
        let shared = Shared(core)
        self.shared = shared
        if let font = Bundle.main.path(forResource: "DejaVuSans", ofType: "ttf") { emu_set_font(core, font) }
        if let roots = Bundle.main.path(forResource: "cacert", ofType: "pem") { emu_set_certificates(core, roots) }
        emu_allow_network(core, UserDefaults.standard.object(forKey: "allowNetwork") as? Bool ?? true)
        emu_use_graphics_chip(core, UserDefaults.standard.object(forKey: "useGraphicsChip") as? Bool ?? true)
        guard emu_load(core, game.url.path) else {
            state = .failed(String(cString: emu_error(core)))
            return
        }
        startAudio(shared)
        let thread = Thread { [weak self, condition] in
            var asked: UInt32 = 0, usesMotion = false, records = false, low: Float = 0, high: Float = 0
            let request = UnsafeMutablePointer<EmuTextRequest>.allocate(capacity: 1)
            defer { request.deallocate() }
            while true {
                condition.lock()
                while let self, (self.paused || self.asking) && !self.stopping { condition.wait() }
                let stop = self?.stopping ?? true
                condition.unlock()
                if stop { return }
                let status = emu_run(shared.core, 8)
                let id = emu_text_request(shared.core, nil)
                if id != asked {
                    asked = id
                    let question = emu_text_request(shared.core, request) == 0 ? nil : TextQuestion(request)
                    // A program may ask again at once; let the last question leave the screen first.
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) { self?.question = question }
                }
                if !usesMotion, emu_wants_motion(shared.core) {
                    usesMotion = true
                    Task { @MainActor in self?.startMotion() }
                }
                if emu_wants_microphone(shared.core) != records {
                    records.toggle()
                    let wanted = records
                    if wanted { self?.holdUntilAnswered() }
                    DispatchQueue.main.async { self?.setMicrophone(wanted) }
                }
                var newLow: Float = 0, newHigh: Float = 0
                emu_get_rumble(shared.core, &newLow, &newHigh)
                if status != EMU_RUNNING { (newLow, newHigh) = (0, 0) }
                if newLow != low || newHigh != high {
                    (low, high) = (newLow, newHigh)
                    Task { @MainActor in self?.setRumble() }
                }
                if status == EMU_RUNNING { continue }
                let result: State = status == EMU_CRASHED ? .failed(String(cString: emu_error(shared.core))) : .finished
                DispatchQueue.main.async { self?.state = result }
                return
            }
        }
        thread.name = "Emulator"
        thread.qualityOfService = .userInteractive
        thread.stackSize = 4 << 20
        thread.start()
    }

    deinit { stop() }

    func stop() {
        condition.lock()
        stopping = true
        condition.broadcast()
        condition.unlock()
        observers.forEach(NotificationCenter.default.removeObserver)
        observers = []
        stopListening()
        audio.stop()
        let feedback = (motion, rumble)
        Task { @MainActor in
            feedback.0.stop()
            feedback.1.stop()
        }
    }

    @MainActor private func startMotion() {
        guard let shared, !stopping else { return }
        motion.start { acceleration, turns in emu_set_motion(shared.core, acceleration, turns) }
    }
    /// Plays the rumble the program wants right now, or none while it isn't running.
    @MainActor private func setRumble() {
        guard let shared, !paused, !stopping, state == .running else { return rumble.stop() }
        var low: Float = 0, high: Float = 0
        emu_get_rumble(shared.core, &low, &high)
        rumble.set(low: low, high: high)
    }

    func setPaused(_ value: Bool) {
        condition.lock()
        paused = value
        condition.broadcast()
        condition.unlock()
        guard state == .running, shared != nil else { return }
        if value { audio.pause() } else { resumeAudio() }
        Task { @MainActor in self.setRumble() }
    }

    func send(_ input: EmuInput) {
        guard let shared else { return }
        var input = input
        emu_set_input(shared.core, &input)
    }

    /// Answers the question on screen; nil cancels it.
    func answer(_ text: String?) {
        guard let shared, let question else { return }
        self.question = nil
        emu_answer_text(shared.core, question.id, text)
    }

    /// Fetches the newest frame if there is one the caller hasn't seen.
    func copyFrame(into pixels: UnsafeMutablePointer<UInt32>, capacity: Int, serial: inout UInt64) -> (width: Int, height: Int)? {
        guard let shared else { return nil }
        var width: UInt32 = 0, height: UInt32 = 0
        guard emu_copy_frame(shared.core, pixels, capacity, &width, &height, &serial) else { return nil }
        return (Int(width), Int(height))
    }

    // MARK: Audio

    private func startAudio(_ shared: Shared) {
        guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48000, channels: 2, interleaved: false) else { return }
        let scratch = Scratch()
        let source = AVAudioSourceNode(format: format) { silence, _, count, list in
            let buffers = UnsafeMutableAudioBufferListPointer(list)
            let wanted = min(Int(count), Scratch.frames)
            let got = emu_read_audio(shared.core, scratch.samples, wanted)
            for channel in 0..<min(2, buffers.count) {
                guard let out = buffers[channel].mData?.assumingMemoryBound(to: Float.self) else { continue }
                for i in 0..<Int(count) { out[i] = i < got ? Float(scratch.samples[i * 2 + channel]) / 32768 : 0 }
            }
            if got == 0 { silence.pointee = true }
            return noErr
        }
        audio.attach(source)
        audio.connect(source, to: audio.mainMixerNode, format: format)
        resumeAudio()
        let center = NotificationCenter.default
        observers = [
            center.addObserver(forName: .AVAudioEngineConfigurationChange, object: audio, queue: .main) { [weak self] _ in
                self?.stopListening()      // the microphone may now deliver another format
                self?.resumeAudio()
            },
            center.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: .main) { [weak self] note in
                if note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt == AVAudioSession.InterruptionType.ended.rawValue { self?.resumeAudio() }
            },
        ]
    }

    private func resumeAudio() {
        guard !paused, !stopping else { return }
        let session = AVAudioSession.sharedInstance()
        if usesMicrophone {
            try? session.setCategory(.playAndRecord, options: [.defaultToSpeaker, .allowBluetoothA2DP, .mixWithOthers])
        } else {
            try? session.setCategory(.ambient)
        }
        try? session.setPreferredIOBufferDuration(0.01)
        try? session.setActive(true)
        if usesMicrophone { listen() }
        try? audio.start()
    }

    /// Follows the program: asks for permission when it first records, and lets go of the microphone when it stops.
    private func setMicrophone(_ wanted: Bool) {
        guard wanted else {
            guard usesMicrophone else { return }
            usesMicrophone = false
            audio.stop()
            stopListening()
            return resumeAudio()
        }
        AVAudioSession.sharedInstance().requestRecordPermission { [weak self] granted in
            DispatchQueue.main.async {
                // Without permission the program hears silence. It may also have stopped recording by now.
                defer { self?.setAsking(false) }
                guard let self, granted, !self.stopping, let shared = self.shared, emu_wants_microphone(shared.core) else { return }
                self.usesMicrophone = true
                self.audio.stop()
                self.resumeAudio()
            }
        }
    }

    /// The program stands still while iOS asks the player, so it doesn't record silence or ask something itself meanwhile.
    private func holdUntilAnswered() {
        if AVAudioSession.sharedInstance().recordPermission == .undetermined { setAsking(true) }
    }
    private func setAsking(_ value: Bool) {
        condition.lock()
        asking = value
        condition.broadcast()
        condition.unlock()
    }

    private func listen() {
        guard !listening, let shared else { return }
        let input = audio.inputNode, native = input.outputFormat(forBus: 0)
        guard native.sampleRate > 0, native.channelCount > 0,
              let wanted = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 48000, channels: 1, interleaved: true),
              let converter = AVAudioConverter(from: native, to: wanted) else { return }
        listening = true
        input.installTap(onBus: 0, bufferSize: 1024, format: native) { heard, _ in
            let room = AVAudioFrameCount(Double(heard.frameLength) * 48000 / native.sampleRate) + 64
            guard let converted = AVAudioPCMBuffer(pcmFormat: wanted, frameCapacity: room) else { return }
            var given = false
            converter.convert(to: converted, error: nil) { _, status in
                status.pointee = given ? .noDataNow : .haveData
                defer { given = true }
                return given ? nil : heard
            }
            if let samples = converted.int16ChannelData?[0] { emu_write_microphone(shared.core, samples, Int(converted.frameLength)) }
        }
    }

    private func stopListening() {
        guard listening else { return }
        listening = false
        audio.inputNode.removeTap(onBus: 0)
    }

    private final class Scratch {
        static let frames = 8192
        let samples = UnsafeMutablePointer<Int16>.allocate(capacity: frames * 2)
        deinit { samples.deallocate() }
    }
}
