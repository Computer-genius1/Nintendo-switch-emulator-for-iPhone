import UIKit

/// On-screen buttons and sticks. One view tracks every finger, so a thumb can slide between buttons.
final class ControlsView: UIView {
    struct Output { var buttons: UInt32 = 0; var left = CGPoint.zero; var right = CGPoint.zero }
    var onChange: ((Output) -> Void)?

    private struct Button { let mask: Int; let label: String; let name: String; var frame = CGRect.zero; var round = true }
    private var buttons: [Button] = [
        .init(mask: EMU_A, label: "A", name: "A"), .init(mask: EMU_B, label: "B", name: "B"), .init(mask: EMU_X, label: "X", name: "X"), .init(mask: EMU_Y, label: "Y", name: "Y"),
        .init(mask: EMU_UP, label: "▲", name: "Up"), .init(mask: EMU_DOWN, label: "▼", name: "Down"), .init(mask: EMU_LEFT, label: "◀", name: "Left"), .init(mask: EMU_RIGHT, label: "▶", name: "Right"),
        .init(mask: EMU_L, label: "L", name: "L", round: false), .init(mask: EMU_ZL, label: "ZL", name: "ZL", round: false),
        .init(mask: EMU_R, label: "R", name: "R", round: false), .init(mask: EMU_ZR, label: "ZR", name: "ZR", round: false),
        .init(mask: EMU_MINUS, label: "−", name: "Minus"), .init(mask: EMU_PLUS, label: "+", name: "Plus"),
    ]
    private var sticks: [CGRect] = [.zero, .zero]
    private var stickTouch: [UITouch?] = [nil, nil]
    private var fingers: Set<UITouch> = []
    private var output = Output()
    private let haptics = UIImpactFeedbackGenerator(style: .light)

    override init(frame: CGRect) {
        super.init(frame: frame)
        isMultipleTouchEnabled = true
        backgroundColor = .clear
        contentMode = .redraw
        accessibilityIdentifier = "controls"
    }
    required init?(coder: NSCoder) { nil }

    static func isLandscape(_ size: CGSize) -> Bool { size.width > size.height }

    override func layoutSubviews() {
        super.layoutSubviews()
        let area = bounds.inset(by: safeAreaInsets).insetBy(dx: 10, dy: 10)
        let landscape = Self.isLandscape(bounds.size)
        let u = min(landscape ? area.height / 7.4 : area.width / 7.6, 62)   // one button
        let top = landscape ? area.minY : area.minY + min(area.width * 9 / 16, area.height * 0.45) + 60
        let leftX = area.minX + 1.5 * u, rightX = area.maxX - 1.5 * u
        let shoulder = CGSize(width: 1.35 * u, height: 0.75 * u)

        func place(_ mask: Int, _ center: CGPoint, _ size: CGSize) {
            if let i = buttons.firstIndex(where: { $0.mask == mask }) {
                buttons[i].frame = CGRect(x: center.x - size.width / 2, y: center.y - size.height / 2, width: size.width, height: size.height)
            }
        }
        func diamond(_ masks: [Int], _ c: CGPoint) {   // top, right, bottom, left
            for (i, d) in [(0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)].enumerated() {
                place(masks[i], CGPoint(x: c.x + d.0 * u * 0.98, y: c.y + d.1 * u * 0.98), CGSize(width: u, height: u))
            }
        }
        let shoulderY = top + shoulder.height / 2
        place(EMU_ZL, CGPoint(x: area.minX + shoulder.width / 2, y: shoulderY), shoulder)
        place(EMU_L, CGPoint(x: area.minX + shoulder.width * 1.6, y: shoulderY), shoulder)
        place(EMU_ZR, CGPoint(x: area.maxX - shoulder.width / 2, y: shoulderY), shoulder)
        place(EMU_R, CGPoint(x: area.maxX - shoulder.width * 1.6, y: shoulderY), shoulder)
        let first = top + shoulder.height + 1.7 * u, second = first + 2.9 * u, stick = 2.3 * u
        sticks[0] = CGRect(x: leftX - stick / 2, y: first - stick / 2, width: stick, height: stick)
        diamond([EMU_X, EMU_A, EMU_B, EMU_Y], CGPoint(x: rightX, y: first))
        diamond([EMU_UP, EMU_RIGHT, EMU_DOWN, EMU_LEFT], CGPoint(x: leftX, y: second))
        sticks[1] = CGRect(x: rightX - stick / 2, y: second - stick / 2, width: stick, height: stick)
        let small = CGSize(width: 0.7 * u, height: 0.7 * u)
        if landscape {
            place(EMU_MINUS, CGPoint(x: leftX + 1.75 * u, y: area.maxY - small.height / 2), small)
            place(EMU_PLUS, CGPoint(x: rightX - 1.75 * u, y: area.maxY - small.height / 2), small)
        } else {
            place(EMU_MINUS, CGPoint(x: area.midX - 0.55 * u, y: shoulderY), small)
            place(EMU_PLUS, CGPoint(x: area.midX + 0.55 * u, y: shoulderY), small)
        }
        accessibilityElements = buttons.map { b in
            let e = UIAccessibilityElement(accessibilityContainer: self)
            e.accessibilityFrameInContainerSpace = b.frame
            e.accessibilityLabel = b.name
            e.accessibilityTraits = [.button, .allowsDirectInteraction]
            return e
        }
        setNeedsDisplay()
    }

    override func draw(_ rect: CGRect) {
        let text: (CGFloat) -> [NSAttributedString.Key: Any] = { [.font: UIFont.systemFont(ofSize: $0, weight: .semibold), .foregroundColor: UIColor.white.withAlphaComponent(0.85)] }
        for b in buttons {
            let path = b.round ? UIBezierPath(ovalIn: b.frame.insetBy(dx: 2, dy: 2)) : UIBezierPath(roundedRect: b.frame.insetBy(dx: 2, dy: 2), cornerRadius: b.frame.height / 3)
            let down = output.buttons & UInt32(b.mask) != 0
            UIColor.white.withAlphaComponent(down ? 0.5 : 0.14).setFill(); path.fill()
            UIColor.white.withAlphaComponent(0.35).setStroke(); path.stroke()
            let attributes = text(b.frame.height * 0.38), size = (b.label as NSString).size(withAttributes: attributes)
            (b.label as NSString).draw(at: CGPoint(x: b.frame.midX - size.width / 2, y: b.frame.midY - size.height / 2), withAttributes: attributes)
        }
        for (i, s) in sticks.enumerated() {
            let ring = UIBezierPath(ovalIn: s.insetBy(dx: 2, dy: 2))
            UIColor.white.withAlphaComponent(0.08).setFill(); ring.fill()
            UIColor.white.withAlphaComponent(0.35).setStroke(); ring.stroke()
            let value = i == 0 ? output.left : output.right, r = s.width * 0.24, reach = s.width / 2 - r
            UIColor.white.withAlphaComponent(stickTouch[i] == nil ? 0.25 : 0.5).setFill()
            UIBezierPath(ovalIn: CGRect(x: s.midX + value.x * reach - r, y: s.midY - value.y * reach - r, width: r * 2, height: r * 2)).fill()
        }
    }

    // Touches that miss every control fall through to the game screen underneath.
    override func point(inside point: CGPoint, with event: UIEvent?) -> Bool {
        !hits(point).isEmpty || sticks.contains { Self.inCircle(point, $0, slack: 1.15) }
    }
    private static func inCircle(_ p: CGPoint, _ r: CGRect, slack: CGFloat) -> Bool { hypot(p.x - r.midX, p.y - r.midY) <= r.width / 2 * slack }
    private func hits(_ p: CGPoint) -> [Int] {
        buttons.filter { $0.round ? Self.inCircle(p, $0.frame, slack: 1.2) : $0.frame.insetBy(dx: -4, dy: -6).contains(p) }.map(\.mask)
    }

    private func update() {
        var next = Output()
        for touch in fingers where !stickTouch.contains(touch) {
            for mask in hits(touch.location(in: self)) { next.buttons |= UInt32(mask) }
        }
        for i in 0..<2 {
            guard let touch = stickTouch[i] else { continue }
            let p = touch.location(in: self), s = sticks[i], reach = s.width * 0.36
            var v = CGPoint(x: (p.x - s.midX) / reach, y: (s.midY - p.y) / reach)
            let length = hypot(v.x, v.y)
            if length > 1 { v.x /= length; v.y /= length }
            if i == 0 { next.left = v } else { next.right = v }
        }
        if next.buttons & ~output.buttons != 0 { haptics.impactOccurred() }
        output = next
        onChange?(next)
        setNeedsDisplay()
    }
    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        for touch in touches {
            fingers.insert(touch)
            let p = touch.location(in: self)
            if hits(p).isEmpty, let i = sticks.firstIndex(where: { Self.inCircle(p, $0, slack: 1.15) }), stickTouch[i] == nil { stickTouch[i] = touch }
        }
        update()
    }
    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) { update() }
    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        for touch in touches {
            fingers.remove(touch)
            for i in 0..<2 where stickTouch[i] === touch { stickTouch[i] = nil }
        }
        update()
    }
    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) { touchesEnded(touches, with: event) }
}
