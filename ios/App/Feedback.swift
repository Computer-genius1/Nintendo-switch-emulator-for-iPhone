import CoreHaptics
import CoreMotion
import GameController
import UIKit

/// Passes the phone's movement to the program. Runs only while a program uses it.
@MainActor
final class MotionInput {
    private let manager = CMMotionManager()
    nonisolated init() {}

    func start(_ send: @escaping (_ acceleration: [Float], _ turns: [Float]) -> Void) {
        guard manager.isDeviceMotionAvailable, !manager.isDeviceMotionActive else { return }
        manager.deviceMotionUpdateInterval = 1.0 / 100
        manager.startDeviceMotionUpdates(to: .main) { motion, _ in
            guard let motion else { return }
            let orientation = MainActor.assumeIsolated { Self.orientation }     // updates arrive on the main queue
            // The program expects x to point right and y up on the screen, however the phone is held.
            func turned(_ x: Double, _ y: Double, _ z: Double) -> [Float] {
                switch orientation {
                case .landscapeRight: return [Float(-y), Float(x), Float(z)]
                case .landscapeLeft: return [Float(y), Float(-x), Float(z)]
                case .portraitUpsideDown: return [Float(-x), Float(-y), Float(z)]
                default: return [Float(x), Float(y), Float(z)]
                }
            }
            let gravity = motion.gravity, push = motion.userAcceleration, rate = motion.rotationRate
            send(turned(gravity.x + push.x, gravity.y + push.y, gravity.z + push.z),
                 turned(rate.x, rate.y, rate.z).map { $0 / (2 * .pi) })
        }
    }
    func stop() { manager.stopDeviceMotionUpdates() }

    private static var orientation: UIInterfaceOrientation {
        UIApplication.shared.connectedScenes.compactMap { ($0 as? UIWindowScene)?.interfaceOrientation }.first ?? .portrait
    }
}

/// Plays a program's rumble on the connected controller, or on the phone itself.
@MainActor
final class Rumble {
    private var engine: CHHapticEngine?
    private var player: CHHapticAdvancedPatternPlayer?
    private var controller: GCController?
    nonisolated init() {}

    func set(low: Float, high: Float) {
        let strength = max(low, high)
        if controller !== GCController.current { stop() }      // move to the controller now in use
        guard strength > 0.01 else {
            try? player?.stop(atTime: CHHapticTimeImmediate)
            player = nil
            return
        }
        do {
            if player == nil { try start() }
            try player?.sendParameters([
                CHHapticDynamicParameter(parameterID: .hapticIntensityControl, value: strength, relativeTime: 0),
                CHHapticDynamicParameter(parameterID: .hapticSharpnessControl, value: high / (low + high), relativeTime: 0),
            ], atTime: CHHapticTimeImmediate)
        } catch { stop() }
    }

    func stop() {
        try? player?.stop(atTime: CHHapticTimeImmediate)
        engine?.stop()
        player = nil
        engine = nil
    }

    private func start() throws {
        if engine == nil {
            controller = GCController.current
            if let haptics = controller?.haptics {
                engine = haptics.createEngine(withLocality: .default)
            } else if CHHapticEngine.capabilitiesForHardware().supportsHaptics {
                engine = try CHHapticEngine()
            }
            engine?.playsHapticsOnly = true
            // iOS can stop the engine at any time; the next change starts a new one.
            engine?.stoppedHandler = { [weak self] _ in Task { @MainActor in self?.player = nil } }
            engine?.resetHandler = { [weak self] in Task { @MainActor in self?.player = nil } }
        }
        guard let engine else { return }
        try engine.start()
        let hum = CHHapticEvent(eventType: .hapticContinuous, parameters: [
            CHHapticEventParameter(parameterID: .hapticIntensity, value: 1),
            CHHapticEventParameter(parameterID: .hapticSharpness, value: 0),
        ], relativeTime: 0, duration: 20)
        let player = try engine.makeAdvancedPlayer(with: CHHapticPattern(events: [hum], parameters: []))
        player.loopEnabled = true
        try player.start(atTime: CHHapticTimeImmediate)
        self.player = player
    }
}
