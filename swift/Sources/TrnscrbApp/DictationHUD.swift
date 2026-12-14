import AppKit
import TrnscrbCore

/// The floating "listening" pill shown while a dictation runs.
///
/// A compact capsule near the bottom of the screen: a pulsing red dot, the
/// label, and three moving level bars. It never takes focus
/// (`orderFrontRegardless`) and is rebuilt per dictation, so a stale hidden
/// window cannot suppress the next one.
///
/// Geometry, colours and strings come from `UISpec` — the same contract the
/// GTK shell renders — so the two platforms cannot drift.
final class DictationHUD {
    private var window: NSWindow?
    private var bars: WaveformView?

    func show() {
        guard window == nil else { return }
        guard let screen = NSScreen.main ?? NSScreen.screens.first else { return }

        // Fresh load per dictation: a spec edit applies to the next pill.
        let spec = UISpec.load()
        let hud = spec.hud
        let width = CGFloat(hud.width)
        let height = CGFloat(hud.height)
        let radius = CGFloat(hud.cornerRadius)

        let visible = screen.visibleFrame
        let origin = NSPoint(
            x: visible.midX - width / 2,
            y: visible.minY + CGFloat(hud.bottomInset))

        let win = NSWindow(
            contentRect: NSRect(origin: origin, size: NSSize(width: width, height: height)),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false)
        win.level = .statusBar
        win.ignoresMouseEvents = true
        win.isOpaque = false
        win.hasShadow = true
        win.hidesOnDeactivate = false
        win.backgroundColor = .clear
        win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]

        let content = NSView(frame: NSRect(x: 0, y: 0, width: width, height: height))
        content.wantsLayer = true
        content.layer?.cornerRadius = radius
        content.layer?.masksToBounds = false
        let bg = UISpec.srgb(hud.background)
        content.layer?.backgroundColor = NSColor(
            srgbRed: bg.r, green: bg.g, blue: bg.b, alpha: bg.a).cgColor
        content.layer?.borderWidth = CGFloat(hud.borderWidth)
        let border = UISpec.srgb(hud.borderColor)
        content.layer?.borderColor = NSColor(
            srgbRed: border.r, green: border.g, blue: border.b, alpha: border.a).cgColor

        // Recording dot, pulsing.
        let dotSize: CGFloat = 8
        let dot = NSView(frame: NSRect(
            x: 18, y: (height - dotSize) / 2, width: dotSize, height: dotSize))
        dot.wantsLayer = true
        dot.layer?.cornerRadius = dotSize / 2
        let dotC = UISpec.srgb(hud.dotColor)
        dot.layer?.backgroundColor = NSColor(
            srgbRed: dotC.r, green: dotC.g, blue: dotC.b, alpha: dotC.a).cgColor
        let pulse = CABasicAnimation(keyPath: "opacity")
        pulse.fromValue = 1.0
        pulse.toValue = 0.3
        pulse.duration = 0.8
        pulse.autoreverses = true
        pulse.repeatCount = .infinity
        pulse.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        dot.layer?.add(pulse, forKey: "pulse")
        content.addSubview(dot)

        // Label.
        let label = NSTextField(labelWithString: spec.strings.listening)
        label.frame = NSRect(x: 34, y: (height - 15) / 2, width: 74, height: 15)
        label.font = NSFont.systemFont(ofSize: CGFloat(hud.fontSize), weight: .medium)
        let labelC = UISpec.srgb(hud.labelColor)
        label.textColor = NSColor(srgbRed: labelC.r, green: labelC.g, blue: labelC.b, alpha: labelC.a)
        label.backgroundColor = .clear
        label.isBordered = false
        content.addSubview(label)

        // Level bars.
        let waveform = WaveformView(frame: NSRect(
            x: width - 44, y: (height - 18) / 2, width: 28, height: 18))
        content.addSubview(waveform)
        waveform.start()
        bars = waveform

        win.contentView = content
        win.alphaValue = 0
        win.orderFrontRegardless()

        NSAnimationContext.runAnimationGroup { context in
            context.duration = 0.14
            win.animator().alphaValue = 1
        }

        self.window = win
    }

    func hide() {
        guard let win = window else { return }
        window = nil
        bars?.stop()
        bars = nil
        NSAnimationContext.runAnimationGroup({ context in
            context.duration = 0.16
            win.animator().alphaValue = 0
        }, completionHandler: {
            win.orderOut(nil)
        })
    }
}

/// Three rounded bars whose heights breathe out of phase — a quiet "audio is
/// coming in" indicator that animates on its own (no per-frame timer).
final class WaveformView: NSView {
    private var bars: [CALayer] = []

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true

        let barWidth: CGFloat = 3
        let spacing: CGFloat = 4
        let heights: [CGFloat] = [8, 14, 10]

        for (index, height) in heights.enumerated() {
            let bar = CALayer()
            bar.bounds = CGRect(x: 0, y: 0, width: barWidth, height: height)
            bar.cornerRadius = barWidth / 2
            bar.backgroundColor = NSColor.white.withAlphaComponent(0.75).cgColor
            bar.anchorPoint = CGPoint(x: 0.5, y: 0.5)
            bar.position = CGPoint(
                x: CGFloat(index) * (barWidth + spacing) + barWidth / 2,
                y: frameRect.height / 2)
            layer?.addSublayer(bar)
            bars.append(bar)
        }
    }

    required init?(coder: NSCoder) { nil }

    func start() {
        let durations: [CFTimeInterval] = [0.62, 0.48, 0.74]
        for (index, bar) in bars.enumerated() {
            let pulse = CABasicAnimation(keyPath: "transform.scale.y")
            pulse.fromValue = 0.35
            pulse.toValue = 1.0
            pulse.duration = durations[index % durations.count]
            pulse.autoreverses = true
            pulse.repeatCount = .infinity
            pulse.timeOffset = Double(index) * 0.18
            pulse.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            bar.add(pulse, forKey: "level")
        }
    }

    func stop() {
        for bar in bars { bar.removeAnimation(forKey: "level") }
    }
}
