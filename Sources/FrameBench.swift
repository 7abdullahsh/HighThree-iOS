import SwiftUI
import UIKit
import UniformTypeIdentifiers

// Gloved-hand tracker benchmark: runs the tracker on recorded JPEG frames, on the phone,
// and reports speed (ms per frame) and how often the hand is found.
//
// Method: MediaPipe's hand-landmark model on a rotated crop. The palm detector is skipped,
// because it never fires on gloves. A crop is found from glove-coloured blobs (blue or dark)
// only when the hand is lost; afterwards the crop comes from the previous landmarks.

struct Pt { var x: Float; var y: Float }

struct Frame {
    let w: Int
    let h: Int
    var px: [UInt8] // RGBA, upright, row 0 = top
}

// MARK: - Loading

func loadUpright(_ url: URL) -> (Frame, UIImage)? {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
    // Raw camera frames are landscape and must be turned 90 degrees clockwise.
    let ui = UIImage(cgImage: cg, scale: 1, orientation: .right)
    let size = CGSize(width: cg.height, height: cg.width)
    let format = UIGraphicsImageRendererFormat()
    format.scale = 1
    format.opaque = true
    let upright = UIGraphicsImageRenderer(size: size, format: format).image { _ in
        ui.draw(in: CGRect(origin: .zero, size: size))
    }
    guard let ucg = upright.cgImage else { return nil }
    let w = ucg.width, h = ucg.height
    var px = [UInt8](repeating: 0, count: w * h * 4)
    let ok: Bool = px.withUnsafeMutableBytes { raw in
        guard let ctx = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                  bytesPerRow: w * 4, space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
        ctx.draw(ucg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return true
    }
    if !ok { return nil }
    return (Frame(w: w, h: h, px: px), upright)
}

// MARK: - Crop

/// Square crop of `size` px centred on (cx, cy), turned so that the image direction `upDeg`
/// (degrees clockwise from image-up) points up in the 224 x 224 output. RGB floats in 0...1.
func makeCrop(_ img: Frame, cx: Float, cy: Float, size: Float, upDeg: Float, out: inout [Float]) {
    let th = upDeg * Float.pi / 180
    let c = cos(th), s = sin(th)
    let sc = 224 / size
    let w = img.w, h = img.h
    let maxX = Float(w - 1), maxY = Float(h - 1)
    img.px.withUnsafeBufferPointer { p in
        out.withUnsafeMutableBufferPointer { o in
            var k = 0
            for v in 0..<224 {
                let b = (Float(v) + 0.5 - 112) / sc
                for u in 0..<224 {
                    let a = (Float(u) + 0.5 - 112) / sc
                    var x = cx + a * c - b * s - 0.5
                    var y = cy + a * s + b * c - 0.5
                    x = min(max(x, 0), maxX)
                    y = min(max(y, 0), maxY)
                    let x0 = Int(x), y0 = Int(y)
                    let x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1)
                    let fx = x - Float(x0), fy = y - Float(y0)
                    let i00 = (y0 * w + x0) * 4, i10 = (y0 * w + x1) * 4
                    let i01 = (y1 * w + x0) * 4, i11 = (y1 * w + x1) * 4
                    for ch in 0..<3 {
                        let top = Float(p[i00 + ch]) * (1 - fx) + Float(p[i10 + ch]) * fx
                        let bottom = Float(p[i01 + ch]) * (1 - fx) + Float(p[i11 + ch]) * fx
                        o[k] = (top * (1 - fy) + bottom * fy) / 255
                        k += 1
                    }
                }
            }
        }
    }
}

// MARK: - Landmark model

final class LandmarkModel {
    private var interpreter: OpaquePointer
    private var input = [Float](repeating: 0, count: 224 * 224 * 3)
    private(set) var calls = 0

    init() throws {
        guard let path = Bundle.main.path(forResource: "hand_landmarks_detector", ofType: "tflite") else {
            throw NSError(domain: "HighThree", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "hand_landmarks_detector.tflite is missing from the app"])
        }
        guard let model = TfLiteModelCreateFromFile(path) else {
            throw NSError(domain: "HighThree", code: 2, userInfo: [NSLocalizedDescriptionKey: "Could not load the model"])
        }
        let options = TfLiteInterpreterOptionsCreate()
        TfLiteInterpreterOptionsSetNumThreads(options, 2)
        guard let interp = TfLiteInterpreterCreate(model, options) else {
            throw NSError(domain: "HighThree", code: 3, userInfo: [NSLocalizedDescriptionKey: "Could not create the interpreter"])
        }
        interpreter = interp
        if TfLiteInterpreterAllocateTensors(interp) != 0 {
            throw NSError(domain: "HighThree", code: 4, userInfo: [NSLocalizedDescriptionKey: "Could not allocate tensors"])
        }
    }

    /// Returns 21 landmarks in image pixels and the hand-presence probability.
    func run(_ img: Frame, cx: Float, cy: Float, size: Float, upDeg: Float) -> ([Pt], Float)? {
        makeCrop(img, cx: cx, cy: cy, size: size, upDeg: upDeg, out: &input)
        guard let inTensor = TfLiteInterpreterGetInputTensor(interpreter, 0) else { return nil }
        let copied = input.withUnsafeBytes { TfLiteTensorCopyFromBuffer(inTensor, $0.baseAddress, $0.count) }
        if copied != 0 || TfLiteInterpreterInvoke(interpreter) != 0 { return nil }
        calls += 1
        do {
            // Outputs: landmarks (63 floats), presence (1), handedness (1), world landmarks (63).
            var landmarks: [Float]?
            var scalars: [Float] = []
            for i in 0..<Int(TfLiteInterpreterGetOutputTensorCount(interpreter)) {
                guard let tensor = TfLiteInterpreterGetOutputTensor(interpreter, Int32(i)) else { continue }
                let count = TfLiteTensorByteSize(tensor) / 4
                var values = [Float](repeating: 0, count: count)
                _ = values.withUnsafeMutableBytes { TfLiteTensorCopyToBuffer(tensor, $0.baseAddress, $0.count) }
                if count == 63 {
                    if landmarks == nil { landmarks = values }
                } else if count == 1 {
                    scalars.append(values[0])
                }
            }
            guard let lm = landmarks, let presence = scalars.first else { return nil }
            let th = upDeg * Float.pi / 180
            let c = cos(th), s = sin(th)
            let sc = size / 224
            var pts: [Pt] = []
            pts.reserveCapacity(21)
            for i in 0..<21 {
                let a = (lm[i * 3] - 112) * sc
                let b = (lm[i * 3 + 1] - 112) * sc
                pts.append(Pt(x: cx + a * c - b * s, y: cy + a * s + b * c))
            }
            return (pts, presence)
        }
    }
}

// MARK: - Seeding from glove-coloured blobs

struct Seed {
    var cx: Float
    var cy: Float
    var size: Float
    var up: Float
}

/// Glove-colour masks at quarter resolution.
struct Masks {
    let step = 4
    var w = 0
    var h = 0
    var blue: [UInt8] = []
    var dark: [UInt8] = []
    func mask(_ kind: String) -> [UInt8] { kind == "blue" ? blue : dark }
}

func buildMasks(_ img: Frame) -> Masks {
    var m = Masks()
    let step = m.step
    let w = img.w / step, h = img.h / step
    m.w = w; m.h = h
    var blue = [UInt8](repeating: 0, count: w * h)
    var dark = [UInt8](repeating: 0, count: w * h)
    for y in 0..<h {
        for x in 0..<w {
            let i = ((y * step + 2) * img.w + (x * step + 2)) * 4
            let r = Float(img.px[i]) / 255, g = Float(img.px[i + 1]) / 255, b = Float(img.px[i + 2]) / 255
            let v = max(r, g, b), mn = min(r, g, b)
            let d = v - mn
            let sat = v > 0 ? d / v : 0
            var hue: Float = 0
            if d > 0 {
                if v == r { hue = 60 * (((g - b) / d).truncatingRemainder(dividingBy: 6)) }
                else if v == g { hue = 60 * ((b - r) / d + 2) }
                else { hue = 60 * ((r - g) / d + 4) }
                if hue < 0 { hue += 360 }
            }
            if hue >= 190 && hue <= 260 && sat > 0.43 && v > 0.235 { blue[y * w + x] = 1 }
            if v < 0.216 && sat < 0.43 { dark[y * w + x] = 1 }
        }
    }
    m.blue = close3x3(blue, w, h)
    m.dark = close3x3(dark, w, h)
    return m
}

/// Candidate crops from the two largest blobs of one colour. Each blob gives two candidates (the axis can point either way).
func seedsFor(_ kind: String, _ masks: Masks) -> [Seed] {
    var seeds: [Seed] = []
    let step = Float(masks.step)
    for blob in largestBlobs(masks.mask(kind), masks.w, masks.h, minFrac: 0.012, maxFrac: 0.45, count: 2) {
        let n = Float(blob.count)
        var mx: Float = 0, my: Float = 0
        for p in blob { mx += Float(p.0); my += Float(p.1) }
        mx /= n; my /= n
        var sxx: Float = 0, syy: Float = 0, sxy: Float = 0
        for p in blob {
            let dx = Float(p.0) - mx, dy = Float(p.1) - my
            sxx += dx * dx; syy += dy * dy; sxy += dx * dy
        }
        let ang = 0.5 * atan2(2 * sxy, sxx - syy)
        let ax = cos(ang), ay = sin(ang)
        var lo: Float = .greatestFiniteMagnitude, hi: Float = -.greatestFiniteMagnitude
        for p in blob {
            let t = (Float(p.0) - mx) * ax + (Float(p.1) - my) * ay
            lo = min(lo, t); hi = max(hi, t)
        }
        let ext = (hi - lo) * step
        let cx = (mx + 0.5) * step, cy = (my + 0.5) * step
        for sgn: Float in [1, -1] {
            let dx = ax * sgn, dy = ay * sgn
            seeds.append(Seed(cx: cx + dx * 0.12 * ext, cy: cy + dy * 0.12 * ext,
                              size: max(ext * 1.35, 120), up: atan2(dx, -dy) * 180 / Float.pi))
        }
    }
    return seeds
}

/// Fraction of the 21 landmarks that sit on (or next to) glove-coloured pixels.
func colourFraction(_ pts: [Pt], _ masks: Masks, _ kind: String) -> Float {
    let m = masks.mask(kind)
    let step = Float(masks.step)
    var good = 0
    for p in pts {
        let xi = Int(p.x / step), yi = Int(p.y / step)
        var hit = false
        for dy in -2...2 {
            for dx in -2...2 {
                let x = xi + dx, y = yi + dy
                if x >= 0 && x < masks.w && y >= 0 && y < masks.h && m[y * masks.w + x] == 1 { hit = true }
            }
        }
        if hit { good += 1 }
    }
    return Float(good) / 21
}

/// Finger bone length compared with palm length: rejects crumpled or impossible skeletons.
func shapeOK(_ pts: [Pt]) -> Bool {
    let palm = hypot(pts[9].x - pts[0].x, pts[9].y - pts[0].y)
    if palm < 15 { return false }
    let mid = hypot(pts[12].x - pts[9].x, pts[12].y - pts[9].y)
    let ratio = mid / palm
    return ratio > 0.3 && ratio < 1.6
}

func angleDiff(_ a: Float, _ b: Float) -> Float {
    var d = (a - b).truncatingRemainder(dividingBy: 360)
    if d > 180 { d -= 360 }
    if d < -180 { d += 360 }
    return abs(d)
}

func close3x3(_ m: [UInt8], _ w: Int, _ h: Int) -> [UInt8] {
    func pass(_ src: [UInt8], dilate: Bool) -> [UInt8] {
        var dst = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                var hit = dilate ? false : true
                for dy in -1...1 {
                    for dx in -1...1 {
                        let xx = x + dx, yy = y + dy
                        let v: UInt8 = (xx >= 0 && xx < w && yy >= 0 && yy < h) ? src[yy * w + xx] : 0
                        if dilate { if v == 1 { hit = true } } else { if v == 0 { hit = false } }
                    }
                }
                dst[y * w + x] = hit ? 1 : 0
            }
        }
        return dst
    }
    return pass(pass(m, dilate: true), dilate: false)
}

func largestBlobs(_ m: [UInt8], _ w: Int, _ h: Int, minFrac: Float, maxFrac: Float, count: Int) -> [[(Int, Int)]] {
    var seen = [Bool](repeating: false, count: w * h)
    var blobs: [[(Int, Int)]] = []
    let total = Float(w * h)
    for start in 0..<(w * h) where m[start] == 1 && !seen[start] {
        var stack = [start]
        seen[start] = true
        var pixels: [(Int, Int)] = []
        while let cur = stack.popLast() {
            let x = cur % w, y = cur / w
            pixels.append((x, y))
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let xx = x + dx, yy = y + dy
                if xx < 0 || xx >= w || yy < 0 || yy >= h { continue }
                let j = yy * w + xx
                if m[j] == 1 && !seen[j] { seen[j] = true; stack.append(j) }
            }
        }
        let frac = Float(pixels.count) / total
        if frac > minFrac && frac < maxFrac { blobs.append(pixels) }
    }
    return Array(blobs.sorted { $0.count > $1.count }.prefix(count))
}

// MARK: - Tracker

enum TrackStatus: String { case track, acquire, lost }

/// Crop (centre, size, rotation) from the previous landmarks: wrist -> middle-finger knuckle points up.
func roiFrom(_ pts: [Pt]) -> (Float, Float, Float, Float) {
    let v = Pt(x: pts[9].x - pts[0].x, y: pts[9].y - pts[0].y)
    let up = atan2(v.x, -v.y)
    var mx: Float = 0, my: Float = 0
    for p in pts { mx += p.x; my += p.y }
    mx /= 21; my /= 21
    let c = cos(up), s = sin(up)
    var aLo: Float = .greatestFiniteMagnitude, aHi: Float = -.greatestFiniteMagnitude
    var bLo: Float = .greatestFiniteMagnitude, bHi: Float = -.greatestFiniteMagnitude
    for p in pts {
        let dx = p.x - mx, dy = p.y - my
        let a = dx * c + dy * s
        let b = -dx * s + dy * c
        aLo = min(aLo, a); aHi = max(aHi, a); bLo = min(bLo, b); bHi = max(bHi, b)
    }
    let size = max(60, max(aHi - aLo, bHi - bLo) * 1.5)
    return (mx + s * 0.1 * size, my - c * 0.1 * size, size, up * 180 / Float.pi)
}

final class GloveTracker {
    let model: LandmarkModel
    var previous: [Pt]?
    var kind: String?          // glove colour that worked last time
    var lastUp: Float?         // last known hand direction
    let acquireThreshold: Float = 0.5
    let trackThreshold: Float = 0.3
    let colourThreshold: Float = 0.6
    /// At most this many model calls are spent searching in one frame, so one bad frame cannot stall the stream.
    let searchBudget = 3

    init(model: LandmarkModel) { self.model = model }

    func update(_ img: Frame) -> ([Pt]?, TrackStatus, Float) {
        // 1. Follow the hand from the previous landmarks.
        if let prev = previous {
            let (cx, cy, size, up) = roiFrom(prev)
            if let (pts, p) = model.run(img, cx: cx, cy: cy, size: size, upDeg: up), p >= trackThreshold, shapeOK(pts) {
                previous = pts
                lastUp = up
                return (pts, .track, p)
            }
            previous = nil
        }
        // 2. Lost: look for the glove colour. Try the colour that worked last time first,
        //    and the direction closest to the last known hand direction first.
        let masks = buildMasks(img)
        var kinds = ["blue", "dark"]
        if let k = kind { kinds = k == "blue" ? ["blue", "dark"] : ["dark", "blue"] }
        var used = 0
        for k in kinds {
            var seeds = seedsFor(k, masks)
            if let up = lastUp { seeds.sort { angleDiff($0.up, up) < angleDiff($1.up, up) } }
            for seed in seeds {
                if used >= searchBudget { break }
                used += 1
                guard let (pts, p) = model.run(img, cx: seed.cx, cy: seed.cy, size: seed.size, upDeg: seed.up) else { continue }
                if p >= acquireThreshold, shapeOK(pts), colourFraction(pts, masks, k) >= colourThreshold {
                    let (cx, cy, size, up) = roiFrom(pts)
                    var final = pts
                    var presence = p
                    if let (pts2, p2) = model.run(img, cx: cx, cy: cy, size: size, upDeg: up), p2 >= trackThreshold, shapeOK(pts2) {
                        final = pts2; presence = max(p, p2)
                    }
                    previous = final
                    kind = k
                    lastUp = roiFrom(final).3
                    return (final, .acquire, presence)
                }
            }
            if used >= searchBudget { break }
        }
        return (nil, .lost, 0)
    }
}

// MARK: - Benchmark runner

let skeletonEdges: [(Int, Int)] = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
                                   (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
                                   (18, 19), (19, 20), (0, 17)]

func drawOverlay(_ base: UIImage, _ pts: [Pt]?) -> UIImage {
    let format = UIGraphicsImageRendererFormat()
    format.scale = 1
    return UIGraphicsImageRenderer(size: base.size, format: format).image { ctx in
        base.draw(at: .zero)
        let g = ctx.cgContext
        if let pts = pts {
            g.setStrokeColor(UIColor.green.cgColor)
            g.setLineWidth(3)
            for (a, b) in skeletonEdges {
                g.move(to: CGPoint(x: CGFloat(pts[a].x), y: CGFloat(pts[a].y)))
                g.addLine(to: CGPoint(x: CGFloat(pts[b].x), y: CGFloat(pts[b].y)))
            }
            g.strokePath()
        } else {
            let text = "LOST" as NSString
            text.draw(at: CGPoint(x: 20, y: 20), withAttributes: [.font: UIFont.boldSystemFont(ofSize: 60),
                                                                  .foregroundColor: UIColor.red])
        }
    }
}

@MainActor
final class Bench: ObservableObject {
    @Published var summary = "Choose a recording folder (it contains a frames folder)."
    @Published var progress = ""
    @Published var overlay: UIImage?
    @Published var csvURL: URL?
    @Published var running = false

    func run(folder: URL) {
        running = true
        csvURL = nil
        summary = "Starting..."
        Task.detached(priority: .userInitiated) { [weak self] in
            await self?.process(folder: folder)
        }
    }

    nonisolated private func process(folder: URL) async {
        let accessed = folder.startAccessingSecurityScopedResource()
        defer { if accessed { folder.stopAccessingSecurityScopedResource() } }

        var framesDir = folder.appendingPathComponent("frames")
        if !FileManager.default.fileExists(atPath: framesDir.path) { framesDir = folder }
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: framesDir.path) else {
            await finish("Could not read the folder.")
            return
        }
        let files = names.filter { $0.lowercased().hasSuffix(".jpg") }.sorted()
        if files.isEmpty { await finish("No .jpg frames found."); return }

        let tracker: GloveTracker
        do { tracker = GloveTracker(model: try LandmarkModel()) } catch {
            await finish("Model error: \(error.localizedDescription)")
            return
        }

        var times: [Double] = []
        var decodeTimes: [Double] = []
        var calls: [Int] = []
        var counts: [TrackStatus: Int] = [.track: 0, .acquire: 0, .lost: 0]
        var rows = ["idx,file,status,ms,model_calls,presence," + (0..<21).map { "x\($0),y\($0)" }.joined(separator: ",")]

        for (index, file) in files.enumerated() {
            let t0 = CFAbsoluteTimeGetCurrent()
            guard let (frame, ui) = loadUpright(framesDir.appendingPathComponent(file)) else { continue }
            let t1 = CFAbsoluteTimeGetCurrent()
            let callsBefore = tracker.model.calls
            let (pts, status, presence) = tracker.update(frame)
            let t2 = CFAbsoluteTimeGetCurrent()

            decodeTimes.append((t1 - t0) * 1000)
            times.append((t2 - t1) * 1000)
            calls.append(tracker.model.calls - callsBefore)
            counts[status, default: 0] += 1

            var row = "\(index),\(file),\(status.rawValue),\(String(format: "%.1f", (t2 - t1) * 1000)),\(calls.last!),\(String(format: "%.2f", presence))"
            if let pts = pts {
                for p in pts { row += ",\(String(format: "%.4f", p.x / Float(frame.w))),\(String(format: "%.4f", p.y / Float(frame.h)))" }
            } else {
                row += String(repeating: ",", count: 42)
            }
            rows.append(row)

            if index % 8 == 0 || index == files.count - 1 {
                let image = drawOverlay(ui, pts)
                let done = index + 1
                let found = counts[.track]! + counts[.acquire]!
                let text = "Frame \(done) / \(files.count)   hand found \(100 * found / done)%   last \(String(format: "%.0f", times.last!)) ms"
                await MainActor.run { self.progress = text; self.overlay = image }
            }
        }

        let sorted = times.sorted()
        let mean = times.reduce(0, +) / Double(times.count)
        let p95 = sorted[min(sorted.count - 1, Int(Double(sorted.count) * 0.95))]
        let n = times.count
        let found = counts[.track]! + counts[.acquire]!
        let over = times.filter { $0 > 33.3 }.count
        let summaryText = """
        Frames: \(n)
        Hand found: \(100 * found / n)%   (track \(counts[.track]!), acquire \(counts[.acquire]!), lost \(counts[.lost]!))
        Tracker time per frame: mean \(String(format: "%.1f", mean)) ms, median \(String(format: "%.1f", sorted[n / 2])) ms, p95 \(String(format: "%.1f", p95)) ms, max \(String(format: "%.0f", sorted.last!)) ms
        Frames over 33 ms: \(over) (\(100 * over / n)%)
        Model calls per frame: mean \(String(format: "%.2f", Double(calls.reduce(0, +)) / Double(n))), max \(calls.max() ?? 0)
        JPEG decode (not part of live use): mean \(String(format: "%.1f", decodeTimes.reduce(0, +) / Double(n))) ms
        """

        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let url = docs.appendingPathComponent("tracker_\(folder.lastPathComponent)_\(Int(Date().timeIntervalSince1970)).csv")
        try? rows.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
        await MainActor.run {
            self.summary = summaryText
            self.csvURL = url
            self.running = false
        }
    }

    nonisolated private func finish(_ message: String) async {
        await MainActor.run { self.summary = message; self.running = false }
    }
}

struct FrameBenchView: View {
    @StateObject private var bench = Bench()
    @State private var picking = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                Text("Glove tracker on recorded frames").font(.headline)
                Button("Choose recording folder") { picking = true }
                    .buttonStyle(.borderedProminent)
                    .disabled(bench.running)
                if bench.running { ProgressView() }
                Text(bench.progress).font(.system(.footnote, design: .monospaced))
                Text(bench.summary).font(.system(.footnote, design: .monospaced))
                if let url = bench.csvURL { ShareLink("Share landmarks CSV", item: url) }
                if let image = bench.overlay {
                    Image(uiImage: image).resizable().scaledToFit().frame(maxHeight: 420)
                }
            }
            .padding()
        }
        .fileImporter(isPresented: $picking, allowedContentTypes: [.folder]) { result in
            if case .success(let url) = result { bench.run(folder: url) }
        }
    }
}
