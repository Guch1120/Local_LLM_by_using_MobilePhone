import CoreGraphics
import Foundation

/// A coarse copy of a screen (12 x 24 colour cells), a cheap description of where things are that a person's
/// demonstrations can be learned from even when the model's own reading of the screen misses it.
enum PixelGrid {
    static let columns = 12
    static let rows = 24
    static var count: Int { columns * rows * 3 }

    static func values(_ image: CGImage) -> [Float]? {
        var bytes = [UInt8](repeating: 0, count: columns * rows * 4)
        let drawn = bytes.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(
                data: buffer.baseAddress, width: columns, height: rows, bitsPerComponent: 8, bytesPerRow: columns * 4,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            ) else { return false }
            // Averages the cells instead of picking single pixels.
            context.interpolationQuality = .medium
            context.draw(image, in: CGRect(x: 0, y: 0, width: columns, height: rows))
            return true
        }
        guard drawn else { return nil }
        return (0..<columns * rows).flatMap { cell in (0..<3).map { Float(bytes[cell * 4 + $0]) / 255 } }
    }

    static func values(jpeg: Data) -> (values: [Float], image: CGImage)? {
        guard let provider = CGDataProvider(data: jpeg as CFData),
              let image = CGImage(jpegDataProviderSource: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent),
              let values = values(image) else { return nil }
        return (values, image)
    }

    /// The screen at `height` x `width`, as three colour planes (red, then green, then blue) of 0...255 values.
    static func planes(_ image: CGImage, height: Int, width: Int) -> [UInt8]? {
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        let drawn = bytes.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(
                data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            ) else { return false }
            context.interpolationQuality = .medium
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { return nil }
        let plane = width * height
        var planes = [UInt8](repeating: 0, count: 3 * plane)
        for cell in 0..<plane { for channel in 0..<3 { planes[channel * plane + cell] = bytes[cell * 4 + channel] } }
        return planes
    }

    /// Mean absolute difference of two grids, 0 (same) ... 1.
    static func change(_ first: [Float], _ second: [Float]) -> Float {
        guard first.count == second.count, !first.isEmpty else { return 1 }
        return zip(first, second).reduce(0) { $0 + abs($1.0 - $1.1) } / Float(first.count)
    }
}
