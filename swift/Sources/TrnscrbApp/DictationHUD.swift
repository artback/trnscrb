import AppKit

/// The floating "listening" chip shown while a dictation runs — the same
/// shape the Python menu-bar app draws: a 64×64 dark rounded square with a
/// native spinner, centred on the screen.
///
/// It never takes focus (`orderFrontRegardless`) and is rebuilt per
/// dictation, so a stale hidden window cannot suppress the next one.
final class DictationHUD {
    private var window: NSWindow?
    private var spinner: SpinnerView?

    private let size: CGFloat = 64

    func show() {
        guard window == nil else { return }
        guard let screen = NSScreen.main ?? NSScreen.screens.first else { return }

        let visible = screen.frame
        let origin = NSPoint(
            x: visible.midX - size / 2,
            y: visible.midY - size / 2)

        let win = NSWindow(
            contentRect: NSRect(origin: origin, size: NSSize(width: size, height: size)),
            styleMask: .borderless,
            backing: .buffered,
            defer: false)
        win.level = .statusBar
        win.ignoresMouseEvents = true
        win.isOpaque = false
        win.hasShadow = true
        win.hidesOnDeactivate = false
        win.backgroundColor = .clear
        win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]

        let content = NSView(frame: NSRect(x: 0, y: 0, width: size, height: size))
        content.wantsLayer = true
        content.layer?.cornerRadius = 14
        content.layer?.masksToBounds = true
        content.layer?.backgroundColor = NSColor(
            srgbRed: 0.10, green: 0.10, blue: 0.12, alpha: 0.95).cgColor
        content.layer?.borderWidth = 1
        content.layer?.borderColor = NSColor(
            srgbRed: 0.25, green: 0.25, blue: 0.28, alpha: 0.5).cgColor

        let spinSize: CGFloat = 24
        let spinner = SpinnerView(frame: NSRect(
            x: (size - spinSize) / 2, y: (size - spinSize) / 2,
            width: spinSize, height: spinSize))
        content.addSubview(spinner)
        spinner.start()

        win.contentView = content
        win.orderFrontRegardless()

        self.window = win
        self.spinner = spinner
    }

    func hide() {
        spinner?.stop()
        window?.orderOut(nil)
        spinner = nil
        window = nil
    }
}

/// A white eight-bar spinner.
///
/// `NSProgressIndicator`'s spinning style follows the system appearance, so
/// on a dark chip in light mode it renders dark-on-dark and nearly
/// disappears. Drawing the bars explicitly keeps the same native shape and
/// is legible in either appearance.
final class SpinnerView: NSView {
    private var bars: [CALayer] = []

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.anchorPoint = CGPoint(x: 0.5, y: 0.5)
        layer?.position = CGPoint(x: frameRect.width / 2, y: frameRect.height / 2)

        let barCount = 8
        let barWidth: CGFloat = 2.4
        let barHeight: CGFloat = 7
        let radius = min(frameRect.width, frameRect.height) / 2 - barHeight / 2 - 1

        for i in 0..<barCount {
            let angle = CGFloat(i) / CGFloat(barCount) * .pi * 2
            let bar = CALayer()
            bar.bounds = CGRect(x: 0, y: 0, width: barWidth, height: barHeight)
            bar.cornerRadius = barWidth / 2
            bar.backgroundColor = NSColor.white.withAlphaComponent(
                0.25 + 0.75 * CGFloat(i) / CGFloat(barCount - 1)).cgColor
            bar.position = CGPoint(
                x: frameRect.width / 2 + sin(angle) * radius,
                y: frameRect.height / 2 + cos(angle) * radius)
            bar.setAffineTransform(CGAffineTransform(rotationAngle: -angle))
            layer?.addSublayer(bar)
            bars.append(bar)
        }
    }

    required init?(coder: NSCoder) { nil }

    func start() {
        let spin = CABasicAnimation(keyPath: "transform.rotation.z")
        spin.fromValue = 0
        spin.toValue = -Double.pi * 2
        spin.duration = 0.9
        spin.repeatCount = .infinity
        spin.isRemovedOnCompletion = false
        layer?.add(spin, forKey: "spin")
    }

    func stop() {
        layer?.removeAnimation(forKey: "spin")
    }
}
