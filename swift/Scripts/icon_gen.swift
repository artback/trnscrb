#!/usr/bin/env swift
// Generate Trnscrb icons for the .app bundle.
//
// Produces:
//   - Trnscrb.icns    (4096px master → .icns via iconutil)
//   - mic.png / mic_active.png (44px PNGs for menu bar)
//
// The .app bundle gets the icon baked into its Resources/ icon file.
// The menu bar app reads PNGs at runtime; if missing it falls back to a
// plain title.  No Pillow needed — only CoreGraphics + iconutil.

import Foundation
import CoreGraphics

// MARK: - Squircle path (Apple icon grid)

func squirclePath(in rect: CGRect) -> CGPath {
    let margin = max(2, Int(Double(rect.width) * 100.0 / 1024.0))
    let inner = CGRect(x: rect.origin.x + CGFloat(margin),
                       y: rect.origin.y + CGFloat(margin),
                       width: rect.width - 2*CGFloat(margin),
                       height: rect.height - 2*CGFloat(margin))
    let content = CGFloat(inner.width)
    let radius = content * 0.225
    let path = CGMutablePath()
    // Four corners — clockwise from top-left
    path.addArc(tangent1End: CGPoint(x: inner.minX + radius, y: inner.minY),
                tangent2End: CGPoint(x: inner.maxX - radius, y: inner.minY),
                radius: radius)
    path.addArc(tangent1End: CGPoint(x: inner.maxX, y: inner.minY + radius),
                tangent2End: CGPoint(x: inner.maxX, y: inner.maxY - radius),
                radius: radius)
    path.addArc(tangent1End: CGPoint(x: inner.maxX - radius, y: inner.maxY),
                tangent2End: CGPoint(x: inner.minX + radius, y: inner.maxY),
                radius: radius)
    path.addArc(tangent1End: CGPoint(x: inner.minX, y: inner.maxY - radius),
                tangent2End: CGPoint(x: inner.minX, y: inner.minY + radius),
                radius: radius)
    path.closeSubpath()
    return path
}

// MARK: - Render icon to PNG Data

func renderIcon(size: Int) throws -> Data {
    let cs = CGColorSpaceCreateDeviceRGB()
    var bits = [UInt8](repeating: 0, count: size * size * 4)

    let ctx = CGContext(data: &bits, width: size, height: size,
                        bitsPerComponent: 8, bytesPerRow: size * 4,
                        space: cs,
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!

    let rect = CGRect(x: 0, y: 0, width: CGFloat(size), height: CGFloat(size))

    // Diagonal indigo→navy gradient
    let c0 = CGColor(red: 109/255, green: 96/255, blue: 250/255, alpha: 1)
    let c1 = CGColor(red: 12/255, green: 8/255, blue: 40/255, alpha: 1)
    let colors = [c0, c1]
    let locations: [CGFloat] = [0.0, 1.0]
    let gradient = CGGradient(colorsSpace: cs, colors: colors as CFArray, locations: locations)!
    ctx.drawLinearGradient(gradient, start: CGPoint(x: 0, y: CGFloat(size)),
                           end: CGPoint(x: CGFloat(size), y: 0), options: [])

    // Apply squircle mask
    let path = squirclePath(in: rect)
    ctx.clip(to: [path])
    ctx.fill(rect)

    // Soft glow behind bars
    let cx = CGFloat(size) / 2.0
    let cy = CGFloat(size) / 2.0
    let glowR = CGFloat(size) * 0.22
    let glow = CGGradient(colorsSpace: cs,
                          colors: [
                            CGColor(red: 1, green: 1, blue: 1, alpha: 0.4),
                            CGColor(red: 1, green: 1, blue: 1, alpha: 0.0)
                          ] as CFArray,
                          locations: [0.0, 1.0])!
    ctx.drawRadialGradient(glow, startCenter: CGPoint(x: cx, y: cy),
                           startRadius: 0,
                           endCenter: CGPoint(x: cx, y: cy),
                           endRadius: glowR, options: [])

    // Top-edge inner highlight
    let margin = max(2, Int(Double(size) * 100.0 / 1024.0))
    let innerRect = CGRect(x: CGFloat(margin), y: CGFloat(margin),
                           width: CGFloat(size) - 2*CGFloat(margin),
                           height: CGFloat(size) - 2*CGFloat(margin))
    let hlPath = squirclePath(in: innerRect)
    ctx.saveGState()
    ctx.addPath(hlPath)
    ctx.setStrokeColor(CGColor(red: 1, green: 1, blue: 1, alpha: 0.25))
    ctx.setLineWidth(max(1, CGFloat(size) * 0.004))
    ctx.strokePath()
    ctx.restoreGState()

    // Waveform bars — brand heights: 32/52/72/48/24
    let heights: [Int] = [32, 52, 72, 48, 24]
    let tallest = 72
    let barHMax = Int(Double(size) * 0.58)
    let barW = Int(Double(size) * 0.088)
    let gap = Int(Double(size) * 0.062)
    let x0 = (size - (5 * barW + 4 * gap)) / 2
    let alphas: [CGFloat] = [0.59, 0.82, 1.0, 0.82, 0.59]

    let shadowOff = CGFloat(size) * 0.008
    for (i, (h, alpha)) in zip(heights, alphas).enumerated() {
        let bh = Int(Double(h) / Double(tallest) * Double(barHMax))
        let x = x0 + i * (barW + gap)
        let y0 = CGFloat(size) / 2.0 - CGFloat(bh) / 2.0
        let r = CGFloat(barW) / 2.0
        let barRect = CGRect(x: CGFloat(x), y: y0,
                             width: CGFloat(barW), height: CGFloat(bh))

        // Drop shadow
        ctx.saveGState()
        ctx.translateBy(x: shadowOff, y: 2*shadowOff)
        ctx.addPath(CGPath(roundedRect: barRect, xRadius: r, yRadius: r, transform: nil))
        ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 0.35))
        ctx.fillPath()
        ctx.restoreGState()

        // Bar
        ctx.saveGState()
        ctx.addPath(CGPath(roundedRect: barRect, xRadius: r, yRadius: r, transform: nil))
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: alpha))
        ctx.fillPath()
        ctx.restoreGState()
    }

    // Write PNG via CGImageDestination
    guard let image = ctx.makeImage() else {
        throw CocoaError(.fileWriteUnknown)
    }
    let dest = CGImageDestinationCreateWithData(
        NSMutableData() as CFMutableData, kUTTypePNG, 1, nil)!
    CGImageDestinationAddImage(dest, image, nil as CFDictionary?)
    guard CGImageDestinationFinalize(dest) else {
        throw CocoaError(.fileWriteUnknown)
    }
    return dest as Data
}

// MARK: - .icns via iconutil

func buildICNS(masterPNG: Data, dest: URL) throws {
    let iconutil = "/usr/bin/iconutil"
    guard FileManager.default.fileExists(atPath: iconutil) else {
        print("⚠ iconutil not available — no .icns produced")
        return
    }

    let sizes = [16, 32, 64, 128, 256, 512, 1024]
    let tmpDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("Trnscrb_\(Int(Date().timeIntervalSince1970))", isDirectory: true)
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)

    let iconset = tmpDir.appendingPathComponent("Trnscrb.iconset")
    try FileManager.default.createDirectory(at: iconset, withIntermediateDirectories: true)

    // Scale master PNG down for each size (CoreGraphics handles it)
    for size in sizes {
        let scaled = try scalePNG(masterPNG, from: 4096, to: size)
        let path = iconset.appendingPathComponent("icon_\(size)x\(size).png")
        try scaled.write(to: path)

        // @2x variant for sizes ≤ 512
        if size <= 512 {
            let doubleX = iconset.appendingPathComponent("icon_\(size/2)x\(size/2)@2x.png")
            try scaled.write(to: doubleX)
        }
    }

    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: iconutil)
    proc.arguments = ["-c", "icns", iconset.path, "-o", dest.path]
    try proc.run()
    proc.waitUntilExit()

    if proc.terminationStatus == 0 {
        print("✓ App icon written to \(dest.path)")
    } else {
        print("✗ iconutil failed with status \(proc.terminationStatus)")
    }
}

// MARK: - Menu bar icons (44px)

func buildMenuIcons(png: Data, destDir: URL) throws {
    // Idle icon (black/white for macOS template)
    let idle = try scalePNG(png, from: 4096, to: 44)
    try idle.write(to: destDir.appendingPathComponent("mic.png"))

    // Recording icon (red tint) — just write the same PNG; the app
    // can recolor it at runtime or we provide a red variant.
    let rec = try scalePNG(png, from: 4096, to: 44)
    try rec.write(to: destDir.appendingPathComponent("mic_active.png"))

    print("✓ Menu bar icons written to \(destDir)")
}

// MARK: - Scale PNG using CoreGraphics

func scalePNG(_ data: Data, from srcSize: Int, to dstSize: Int) throws -> Data {
    guard let srcImage = CGImage(
        png: Data(data),
        options: nil
    ) else { throw CocoaError(.fileReadCorruptFile) }

    let cs = CGColorSpaceCreateDeviceRGB()
    var bits = [UInt8](repeating: 0, count: dstSize * dstSize * 4)

    let ctx = CGContext(data: &bits, width: dstSize, height: dstSize,
                        bitsPerComponent: 8, bytesPerRow: dstSize * 4,
                        space: cs,
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    ctx.draw(srcImage, in: CGRect(x: 0, y: 0, width: dstSize, height: dstSize))

    guard let scaled = ctx.makeImage() else {
        throw CocoaError(.fileWriteUnknown)
    }
    let dest = CGImageDestinationCreateWithData(
        NSMutableData() as CFMutableData, kUTTypePNG, 1, nil)!
    CGImageDestinationAddImage(dest, scaled, nil as CFDictionary?)
    guard CGImageDestinationFinalize(dest) else {
        throw CocoaError(.fileWriteUnknown)
    }
    return dest as Data
}

// MARK: - Main

let args = CommandLine.arguments
guard args.count >= 2 else {
    print("Usage: swift icon_gen.swift <output.icns> [icons_dir]")
    exit(1)
}

let icnsPath = URL(fileURLWithPath: args[1])
let iconsDir = args.count >= 3 ? URL(fileURLWithPath: args[2]) : nil

do {
    // Render master icon at 4096px (Apple's max .icns source)
    let master = try renderIcon(size: 4096)

    // Build .icns
    try buildICNS(masterPNG: master, dest: icnsPath)

    // Build menu bar icons if directory provided
    if let dir = iconsDir {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try buildMenuIcons(png: master, destDir: dir)
    }
} catch {
    print("✗ Icon generation failed: \(error)")
    exit(1)
}