import SwiftUI
import AVFoundation

@main
struct HighThreeApp: App {
    var body: some Scene {
        WindowGroup { ContentView() }
    }
}

struct ContentView: View {
    @StateObject private var camera = Camera()

    var body: some View {
        ZStack(alignment: .bottom) {
            CameraPreview(session: camera.session).ignoresSafeArea()
            Text(camera.status)
                .padding()
                .background(.black.opacity(0.6))
                .foregroundStyle(.white)
                .clipShape(RoundedRectangle(cornerRadius: 12))
                .padding(.bottom, 30)
        }
        .task { await camera.start() }
    }
}

final class Camera: ObservableObject {
    let session = AVCaptureSession()
    @Published var status = "Starting camera..."
    private let queue = DispatchQueue(label: "camera")

    @MainActor
    func start() async {
        guard await AVCaptureDevice.requestAccess(for: .video) else {
            status = "Camera access denied. Allow it in Settings."
            return
        }
        let lidar = AVCaptureDevice.default(.builtInLiDARDepthCamera, for: .video, position: .back)
        let fallback = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
        guard let device = lidar ?? fallback,
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else {
            status = "Could not open the camera."
            return
        }
        session.addInput(input)
        status = lidar != nil ? "LiDAR camera found" : "No LiDAR camera"
        queue.async { self.session.startRunning() }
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
