import SwiftUI
import UIKit

/// Shows the game's picture, letterboxed, and reports touches on it in 1280x720 coordinates.
final class ScreenView: UIView {
    private let session: EmulatorSession
    private let picture = CALayer()
    private var link: CADisplayLink?
    private var serial: UInt64 = 0
    private var size = CGSize(width: 1280, height: 720)
    private var fingers: [UITouch: UInt32] = [:]
    var onTouches: (([EmuTouch]) -> Void)?
    var smooth = false { didSet { applyScaling() } }

    init(session: EmulatorSession) {
        self.session = session
        super.init(frame: .zero)
        isMultipleTouchEnabled = true
        picture.contentsGravity = .resize
        layer.addSublayer(picture)
        isAccessibilityElement = true
        accessibilityIdentifier = "screen"
        accessibilityLabel = "Game screen"
        accessibilityTraits = .allowsDirectInteraction
        applyScaling()
    }
    required init?(coder: NSCoder) { nil }

    private func applyScaling() { picture.magnificationFilter = smooth ? .linear : .nearest }

    override func didMoveToWindow() {
        super.didMoveToWindow()
        link?.invalidate()
        link = nil
        guard window != nil else { return }
        let proxy = LinkProxy(self)   // a display link keeps its target alive
        let link = CADisplayLink(target: proxy, selector: #selector(LinkProxy.tick))
        link.add(to: .main, forMode: .common)
        self.link = link
    }

    private final class LinkProxy {
        weak var view: ScreenView?
        init(_ view: ScreenView) { self.view = view }
        @objc func tick(_ link: CADisplayLink) { if let view { view.refresh() } else { link.invalidate() } }
    }

    private func refresh() {
        let capacity = 1920 * 1080
        guard let buffer = PixelPool.shared.take(capacity) else { return }
        guard let (width, height) = session.copyFrame(into: buffer.pixels, capacity: capacity, serial: &serial) else { return }
        let info = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue
        guard let provider = CGDataProvider(dataInfo: Unmanaged.passRetained(buffer).toOpaque(), data: buffer.pixels, size: width * height * 4,
                                            releaseData: { info, _, _ in if let info { Unmanaged<PixelBuffer>.fromOpaque(info).release() } }),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                                  space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: info), provider: provider,
                                  decode: nil, shouldInterpolate: false, intent: .defaultIntent) else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        picture.contents = image
        CATransaction.commit()
        let newSize = CGSize(width: width, height: height)
        if newSize != size { size = newSize; setNeedsLayout() }
        accessibilityValue = "\(serial)"
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        let scale = min(bounds.width / size.width, bounds.height / size.height)
        let fitted = CGSize(width: size.width * scale, height: size.height * scale)
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        picture.frame = CGRect(x: (bounds.width - fitted.width) / 2, y: (bounds.height - fitted.height) / 2, width: fitted.width, height: fitted.height)
        CATransaction.commit()
    }

    // MARK: Touch

    private func report() {
        let area = picture.frame
        guard area.width > 0 else { return }
        onTouches?(fingers.map { touch, id in
            let p = touch.location(in: self)
            let x = min(max((p.x - area.minX) / area.width, 0), 1) * 1279, y = min(max((p.y - area.minY) / area.height, 0), 1) * 719
            return EmuTouch(id: id, x: UInt32(x), y: UInt32(y))
        }.sorted { $0.id < $1.id })
    }
    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        for touch in touches where picture.frame.contains(touch.location(in: self)) {
            fingers[touch] = (0...).lazy.map(UInt32.init).first { !self.fingers.values.contains($0) } ?? 0
        }
        report()
    }
    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) { report() }
    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) { touches.forEach { fingers[$0] = nil }; report() }
    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) { touchesEnded(touches, with: event) }
}

/// A frame-sized buffer handed to Core Graphics and recycled when the image is released.
final class PixelBuffer {
    let pixels: UnsafeMutablePointer<UInt32>
    let capacity: Int
    init(_ capacity: Int) { self.capacity = capacity; pixels = .allocate(capacity: capacity) }
    init(reusing pixels: UnsafeMutablePointer<UInt32>, _ capacity: Int) { self.pixels = pixels; self.capacity = capacity }
    deinit { PixelPool.shared.give(pixels, capacity) }
}
final class PixelPool {
    static let shared = PixelPool()
    private let lock = NSLock()
    private var free: [UnsafeMutablePointer<UInt32>] = []
    private var size = 0

    func take(_ capacity: Int) -> PixelBuffer? {
        lock.lock(); defer { lock.unlock() }
        size = capacity
        return free.popLast().map { PixelBuffer(reusing: $0, capacity) } ?? PixelBuffer(capacity)
    }
    func give(_ pixels: UnsafeMutablePointer<UInt32>, _ capacity: Int) {
        lock.lock(); defer { lock.unlock() }
        if capacity == size && free.count < 3 { free.append(pixels) } else { pixels.deallocate() }
    }
}
