import SwiftUI
import AVFoundation
import MediaPipeTasksVision

@main
struct HighThreeApp: App {
    var body: some Scene {
        WindowGroup { ContentView() }
    }
}

struct Point3 {
    let x: Float
    let y: Float
    let z: Float
}

// Flexion at joint b: 0 = straight, 90 = right angle (same maths as JointAngles.kt).
func flexion(_ a: Point3, _ b: Point3, _ c: Point3) -> Float {
    let u = (a.x - b.x, a.y - b.y, a.z - b.z)
    let v = (c.x - b.x, c.y - b.y, c.z - b.z)
    let nu = (u.0 * u.0 + u.1 * u.1 + u.2 * u.2).squareRoot()
    let nv = (v.0 * v.0 + v.1 * v.1 + v.2 * v.2).squareRoot()
    if nu < 1e-9 || nv < 1e-9 { return 0 }
    let cosine = (u.0 * v.0 + u.1 * v.1 + u.2 * v.2) / (nu * nv)
    return 180 - acos(min(1, max(-1, cosine))) * 180 / Float.pi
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

            VStack(spacing: 4) {
                Text(tracker.status)
                ForEach(tracker.angles, id: \.self) { Text($0) }
            }
            .font(.system(.body, design: .monospaced))
            .padding()
            .background(.black.opacity(0.6))
            .foregroundStyle(.white)
            .clipShape(RoundedRectangle(cornerRadius: 12))
            .padding(.bottom, 30)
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

final class HandTracker: NSObject, ObservableObject,
                         AVCaptureVideoDataOutputSampleBufferDelegate,
                         HandLandmarkerLiveStreamDelegate {
    let session = AVCaptureSession()
    @Published var status = "Starting camera..."
    @Published var points: [CGPoint] = []
    @Published var angles: [String] = []
    @Published var imageSize = CGSize.zero

    private let queue = DispatchQueue(label: "camera")
    private var landmarker: HandLandmarker?
    private var lastTimestamp = 0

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
        options.runningMode = .liveStream
        options.numHands = 1
        options.handLandmarkerLiveStreamDelegate = self
        do {
            landmarker = try HandLandmarker(options: options)
        } catch {
            status = "Model error: \(error.localizedDescription)"
            return
        }

        let lidar = AVCaptureDevice.default(.builtInLiDARDepthCamera, for: .video, position: .back)
        let fallback = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)

        guard let device = lidar ?? fallback,
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input), session.canAddOutput(output) else {
            status = "Could not open the camera."
            return
        }
        session.addInput(input)
        session.addOutput(output)
        if let connection = output.connection(with: .video), connection.isVideoRotationAngleSupported(90) {
            connection.videoRotationAngle = 90
        }
        status = "Show your hand"
        queue.async { self.session.startRunning() }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let buffer = CMSampleBufferGetImageBuffer(sampleBuffer),
              let image = try? MPImage(sampleBuffer: sampleBuffer) else { return }
        let size = CGSize(width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer))
        DispatchQueue.main.async { if self.imageSize != size { self.imageSize = size } }

        let time = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let timestamp = max(Int(CMTimeGetSeconds(time) * 1000), lastTimestamp + 1)
        lastTimestamp = timestamp
        try? landmarker?.detectAsync(image: image, timestampInMilliseconds: timestamp)
    }

    func handLandmarker(_ handLandmarker: HandLandmarker, didFinishDetection result: HandLandmarkerResult?,
                        timestampInMilliseconds: Int, error: Error?) {
        var newPoints: [CGPoint] = []
        var lines: [String] = []
        if let hand = result?.landmarks.first, let world = result?.worldLandmarks.first {
            newPoints = hand.map { CGPoint(x: CGFloat($0.x), y: CGFloat($0.y)) }
            let w = world.map { Point3(x: $0.x, y: $0.y, z: $0.z) }
            let joints: [(String, Int, Int, Int)] = [
                ("Thumb  IP ", 2, 3, 4), ("Index  PIP", 5, 6, 7), ("Middle PIP", 9, 10, 11),
                ("Ring   PIP", 13, 14, 15), ("Pinky  PIP", 17, 18, 19)
            ]
            lines = joints.map { "\($0.0) \(Int(flexion(w[$0.1], w[$0.2], w[$0.3]).rounded()))°" }
        }
        DispatchQueue.main.async {
            self.points = newPoints
            self.angles = lines
            self.status = newPoints.isEmpty ? "Show your hand" : "Raw angles (RGB only)"
        }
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
