import AVFoundation
import UIKit

/// Runs one game on its own thread, from start until it ends or the player closes it.
final class EmulatorSession: ObservableObject {
    enum State: Equatable { case running, finished, failed(String) }
    @Published private(set) var state: State = .running

    private final class Shared {
        let core: OpaquePointer
        init(_ core: OpaquePointer) { self.core = core }
        deinit { emu_destroy(core) }   // after the thread, audio and screen have all let go
    }
    private var shared: Shared?
    private let condition = NSCondition()
    private var paused = false, stopping = false
    private let audio = AVAudioEngine()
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
        guard emu_load(core, game.url.path) else {
            state = .failed(String(cString: emu_error(core)))
            return
        }
        startAudio(shared)
        let thread = Thread { [weak self, condition] in
            while true {
                condition.lock()
                while let self, self.paused && !self.stopping { condition.wait() }
                let stop = self?.stopping ?? true
                condition.unlock()
                if stop { return }
                let status = emu_run(shared.core, 8)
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
        audio.stop()
    }

    func setPaused(_ value: Bool) {
        condition.lock()
        paused = value
        condition.broadcast()
        condition.unlock()
        guard state == .running, shared != nil else { return }
        if value { audio.pause() } else { resumeAudio() }
    }

    func send(_ input: EmuInput) {
        guard let shared else { return }
        var input = input
        emu_set_input(shared.core, &input)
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
            center.addObserver(forName: .AVAudioEngineConfigurationChange, object: audio, queue: .main) { [weak self] _ in self?.resumeAudio() },
            center.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: .main) { [weak self] note in
                if note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt == AVAudioSession.InterruptionType.ended.rawValue { self?.resumeAudio() }
            },
        ]
    }

    private func resumeAudio() {
        guard !paused, !stopping else { return }
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(.ambient)
        try? session.setPreferredIOBufferDuration(0.01)
        try? session.setActive(true)
        try? audio.start()
    }

    private final class Scratch {
        static let frames = 8192
        let samples = UnsafeMutablePointer<Int16>.allocate(capacity: frames * 2)
        deinit { samples.deallocate() }
    }
}
