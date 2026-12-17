import SwiftUI
import AVFoundation
import MediaPipeTasksVision
import simd

@main
struct HighThreeApp: App {
    var body: some Scene {
        WindowGroup {
            TabView {
                ContentView().tabItem { Label("Live", systemImage: "hand.raised") }
                FrameBenchView().tabItem { Label("Frames", systemImage: "photo.stack") }
            }
        }
    }
}

// (name, joint before, joint, joint after)
let fingerJoints: [(String, Int, Int, Int)] = [
    ("Thumb", 2, 3, 4), ("Index", 5, 6, 7), ("Middle", 9, 10, 11),
    ("Ring", 13, 14, 15), ("Pinky", 17, 18, 19)
]

// Flexion at joint b: 0 = straight, 90 = right angle (same maths as JointAngles.kt).
func flexion(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>) -> Float? {
    let u = a - b
    let v = c - b
    let nu = simd_length(u)
    let nv = simd_length(v)
    if nu < 1e-9 || nv < 1e-9 { return nil }
    let cosine = simd_dot(u, v) / (nu * nv)
    return 180 - acos(min(1, max(-1, cosine))) * 180 / Float.pi
}

func degrees(_ value: Float?) -> String {
    guard let value = value else { return "--" }
    return "\(Int(value.rounded()))°"
}

struct ContentView: View {
    @StateObject private var tracker = HandTracker()

    var body: some View {
        ZStack(alignment: .bottom) {
            ZStack {
                CameraPreview(session: tracker.session)
                Skeleton(points: tracker.points, imageSize: tracker.imageSize)
            }
            .ignoresSafeArea()

            VStack(spacing: 8) {
                Text(tracker.status)
                ForEach(tracker.lines, id: \.self) { Text($0) }

                Picker("Reference", selection: $tracker.reference) {
                    ForEach(["none", "0", "30", "60", "90"], id: \.self) { Text($0) }
                }
                Picker("View", selection: $tracker.viewName) {
                    ForEach(["palm", "back", "side"], id: \.self) { Text($0) }
                }

                HStack(spacing: 20) {
                    Button(tracker.isRecording ? "Stop" : "Record") { tracker.toggleRecording() }
                        .buttonStyle(.borderedProminent)
                        .tint(tracker.isRecording ? .red : .blue)
                    if let url = tracker.fileURL {
                        ShareLink("Share CSV", item: url)
                    }
                }
            }
            .pickerStyle(.segmented)
            .font(.system(.footnote, design: .monospaced))
            .padding()
            .background(.black.opacity(0.65))
            .foregroundStyle(.white)
            .environment(\.colorScheme, .dark)
            .clipShape(RoundedRectangle(cornerRadius: 12))
            .padding(.horizontal, 12)
            .padding(.bottom, 8)
        }
        .task { await tracker.start() }
    }
}

struct Skeleton: View {
    let points: [CGPoint]
    let imageSize: CGSize

    private let chains = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12],
                          [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]]

    var body: some View {
        Canvas { context, size in
            guard points.count == 21, imageSize.width > 0, imageSize.height > 0 else { return }
            // Match the preview's aspect-fill crop.
            let scale = max(size.width / imageSize.width, size.height / imageSize.height)
            let dx = (size.width - imageSize.width * scale) / 2
            let dy = (size.height - imageSize.height * scale) / 2
            let p = points.map {
                CGPoint(x: $0.x * imageSize.width * scale + dx, y: $0.y * imageSize.height * scale + dy)
            }
            for chain in chains {
                var path = Path()
                path.addLines(chain.map { p[$0] })
                context.stroke(path, with: .color(.green), lineWidth: 3)
            }
            for point in p {
                let dot = CGRect(x: point.x - 4, y: point.y - 4, width: 8, height: 8)
                context.fill(Path(ellipseIn: dot), with: .color(.white))
            }
        }
    }
}

final class HandTracker: NSObject, ObservableObject, AVCaptureDataOutputSynchronizerDelegate {
    let session = AVCaptureSession()
    @Published var status = "Starting camera..."
    @Published var points: [CGPoint] = []
    @Published var lines: [String] = []
    @Published var imageSize = CGSize.zero
    @Published var reference = "none"
    @Published var viewName = "palm"
    @Published var isRecording = false
    @Published var fileURL: URL?

    private let queue = DispatchQueue(label: "camera")
    private let videoOutput = AVCaptureVideoDataOutput()
    private let depthOutput = AVCaptureDepthDataOutput()
    private var synchronizer: AVCaptureDataOutputSynchronizer?
    private var landmarker: HandLandmarker?
    private var lastTimestamp = 0

    // Used only on `queue`.
    private var rows: [String]?
    private var rowPrefix = ""

    @MainActor
    func start() async {
        guard await AVCaptureDevice.requestAccess(for: .video) else {
            status = "Camera access denied. Allow it in Settings."
            return
        }
        guard let path = Bundle.main.path(forResource: "hand_landmarker", ofType: "task") else {
            status = "Hand model is missing."
            return
        }
        let options = HandLandmarkerOptions()
        options.baseOptions.modelAssetPath = path
        options.runningMode = .video
        options.numHands = 1
        do {
            landmarker = try HandLandmarker(options: options)
        } catch {
            status = "Model error: \(error.localizedDescription)"
            return
        }
        if let problem = configureCamera() {
            status = problem
            return
        }
        status = "Show your hand"
        queue.async { self.session.startRunning() }
    }

    private func configureCamera() -> String? {
        guard let device = AVCaptureDevice.default(.builtInLiDARDepthCamera, for: .video, position: .back) else {
            return "No LiDAR camera"
        }
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        depthOutput.alwaysDiscardsLateDepthData = true
        depthOutput.isFilteringEnabled = false

        guard let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
            return "Could not open the camera."
        }
        session.addInput(input)
        guard session.canAddOutput(videoOutput), session.canAddOutput(depthOutput) else {
            return "Could not add camera outputs."
        }
        session.addOutput(videoOutput)
        session.addOutput(depthOutput)

        let depthTypes: [OSType] = [kCVPixelFormatType_DepthFloat32, kCVPixelFormatType_DepthFloat16]
        func depthFormats(_ format: AVCaptureDevice.Format) -> [AVCaptureDevice.Format] {
            format.supportedDepthDataFormats.filter {
                depthTypes.contains(CMFormatDescriptionGetMediaSubType($0.formatDescription))
            }
        }
        let format = device.formats.last { f in
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            return d.width == 1920 && d.height == 1440 && !depthFormats(f).isEmpty
        }
        guard let videoFormat = format,
              let depthFormat = depthFormats(videoFormat).max(by: {
                  CMVideoFormatDescriptionGetDimensions($0.formatDescription).width
                      < CMVideoFormatDescriptionGetDimensions($1.formatDescription).width
              }) else {
            return "No suitable depth format."
        }
        do {
            try device.lockForConfiguration()
            device.activeFormat = videoFormat
            device.activeDepthDataFormat = depthFormat
            device.unlockForConfiguration()
        } catch {
            return "Camera setup failed."
        }

        // Rotate the colour image to portrait. The depth map stays in sensor orientation.
        if let connection = videoOutput.connection(with: .video), connection.isVideoRotationAngleSupported(90) {
            connection.videoRotationAngle = 90
        }
        synchronizer = AVCaptureDataOutputSynchronizer(dataOutputs: [videoOutput, depthOutput])
        synchronizer?.setDelegate(self, queue: queue)
        return nil
    }

    func toggleRecording() {
        if isRecording {
            isRecording = false
            queue.async { self.saveCSV() }
        } else {
            isRecording = true
            fileURL = nil
            let prefix = "\(reference),\(viewName)"
            queue.async {
                self.rowPrefix = prefix
                self.rows = []
            }
        }
    }

    private func saveCSV() {
        guard let data = rows else { return }
        rows = nil
        var header = ["time_ms", "reference_deg", "view"]
        for joint in fingerJoints {
            header.append("\(joint.0)_rgb")
            header.append("\(joint.0)_lidar")
        }
        for i in 0..<21 {
            header += ["u\(i)", "v\(i)", "wx\(i)", "wy\(i)", "wz\(i)", "depth\(i)"]
        }
        let text = ([header.joined(separator: ",")] + data).joined(separator: "\n")
        let name = "hand_\(Int(Date().timeIntervalSince1970)).csv"
        let url = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent(name)
        do {
            try text.write(to: url, atomically: true, encoding: .utf8)
            DispatchQueue.main.async { self.fileURL = url }
        } catch {
            DispatchQueue.main.async { self.status = "Could not save the CSV." }
        }
    }

    func dataOutputSynchronizer(_ synchronizer: AVCaptureDataOutputSynchronizer,
                                didOutput collection: AVCaptureSynchronizedDataCollection) {
        guard let video = collection.synchronizedData(for: videoOutput) as? AVCaptureSynchronizedSampleBufferData,
              let depth = collection.synchronizedData(for: depthOutput) as? AVCaptureSynchronizedDepthData,
              !video.sampleBufferWasDropped, !depth.depthDataWasDropped,
              let buffer = CMSampleBufferGetImageBuffer(video.sampleBuffer),
              let image = try? MPImage(sampleBuffer: video.sampleBuffer) else { return }

        let size = CGSize(width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer))
        let time = CMSampleBufferGetPresentationTimeStamp(video.sampleBuffer)
        let timestamp = max(Int(CMTimeGetSeconds(time) * 1000), lastTimestamp + 1)
        lastTimestamp = timestamp

        let result = try? landmarker?.detect(videoFrame: image, timestampInMilliseconds: timestamp)
        guard let hand = result?.landmarks.first, let world = result?.worldLandmarks.first else {
            DispatchQueue.main.async {
                self.imageSize = size
                self.points = []
                self.lines = []
                self.status = "Show your hand"
            }
            return
        }

        let image2D = hand.map { CGPoint(x: CGFloat($0.x), y: CGFloat($0.y)) }
        let rgb3D = world.map { SIMD3<Float>($0.x, $0.y, $0.z) }
        let (lidar3D, depths) = backProject(image2D, depth.depthData)

        var newLines = ["        RGB   LiDAR"]
        var values: [String] = []
        for joint in fingerJoints {
            let rgb = flexion(rgb3D[joint.1], rgb3D[joint.2], rgb3D[joint.3])
            var lidar: Float?
            if let a = lidar3D[joint.1], let b = lidar3D[joint.2], let c = lidar3D[joint.3] {
                lidar = flexion(a, b, c)
            }
            let name = joint.0.padding(toLength: 7, withPad: " ", startingAt: 0)
            newLines.append("\(name) \(degrees(rgb))   \(degrees(lidar))")
            values.append(rgb.map { String($0) } ?? "")
            values.append(lidar.map { String($0) } ?? "")
        }

        if rows != nil {
            var row = ["\(timestamp)", rowPrefix] + values
            for i in 0..<21 {
                row += ["\(hand[i].x)", "\(hand[i].y)", "\(world[i].x)", "\(world[i].y)", "\(world[i].z)"]
                row.append(depths[i].map { String($0) } ?? "")
            }
            rows?.append(row.joined(separator: ","))
        }

        let distance = depths[0].map { "Wrist: \(Int(($0 * 100).rounded())) cm" } ?? "No depth at wrist"
        DispatchQueue.main.async {
            self.imageSize = size
            self.points = image2D
            self.lines = newLines
            self.status = distance
        }
    }

    // Turns each landmark into a 3D point (metres) using the LiDAR depth under it.
    private func backProject(_ points: [CGPoint], _ source: AVDepthData) -> ([SIMD3<Float>?], [Float?]) {
        var positions = [SIMD3<Float>?](repeating: nil, count: points.count)
        var depths = [Float?](repeating: nil, count: points.count)
        let data = source.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32)
        let map = data.depthDataMap
        guard let calibration = data.cameraCalibrationData else { return (positions, depths) }

        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(map) else { return (positions, depths) }
        let width = CVPixelBufferGetWidth(map)
        let height = CVPixelBufferGetHeight(map)
        let rowBytes = CVPixelBufferGetBytesPerRow(map)

        let k = calibration.intrinsicMatrix
        let scale = Float(width) / Float(calibration.intrinsicMatrixReferenceDimensions.width)
        let fx = k.columns.0.x * scale
        let fy = k.columns.1.y * scale
        let cx = k.columns.2.x * scale
        let cy = k.columns.2.y * scale

        for (i, point) in points.enumerated() {
            // Portrait image (u, v) -> sensor-oriented depth map (v, 1 - u).
            let x = Float(point.y) * Float(width)
            let y = (1 - Float(point.x)) * Float(height)
            guard x >= 0, y >= 0, x < Float(width), y < Float(height) else { continue }
            var samples: [Float] = []
            for row in max(0, Int(y) - 1)...min(height - 1, Int(y) + 1) {
                let line = base.advanced(by: row * rowBytes).assumingMemoryBound(to: Float32.self)
                for column in max(0, Int(x) - 1)...min(width - 1, Int(x) + 1) {
                    let z = line[column]
                    if z.isFinite && z > 0 { samples.append(z) }
                }
            }
            if samples.isEmpty { continue }
            samples.sort()
            let z = samples[samples.count / 2]
            depths[i] = z
            positions[i] = SIMD3<Float>((x - cx) * z / fx, (y - cy) * z / fy, z)
        }

        // A point far from the wrist in depth has hit the background.
        if let wrist = depths.first ?? nil {
            for i in points.indices {
                if let z = depths[i], abs(z - wrist) > 0.2 { positions[i] = nil }
            }
        }
        return (positions, depths)
    }
}

struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    }

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        let layer = view.layer as! AVCaptureVideoPreviewLayer
        layer.session = session
        layer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}
