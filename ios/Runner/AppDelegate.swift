import Flutter
import UIKit
import MediaPipeTasksVision

@main
@objc class AppDelegate: FlutterAppDelegate {
  private var handLandmarker: HandLandmarker?

  override func application(
    _ application: UIApplication,
    didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?
  ) -> Bool {
    GeneratedPluginRegistrant.register(with: self)

    if let controller = window?.rootViewController as? FlutterViewController {
      let channel = FlutterMethodChannel(
        name: "com.aslmobile/hand_landmarker",
        binaryMessenger: controller.binaryMessenger
      )
      channel.setMethodCallHandler { [weak self] (call, result) in
        guard let self = self else { return }
        switch call.method {
        case "init":
          let ok = self.initLandmarker(controller: controller)
          result(ok)
        case "detect":
          guard let args = call.arguments as? [String: Any],
                let typedData = args["bytes"] as? FlutterStandardTypedData,
                let width = args["width"] as? Int,
                let height = args["height"] as? Int,
                let bytesPerRow = args["bytesPerRow"] as? Int else {
            result(nil)
            return
          }
          let coords = self.detectHand(
            data: typedData.data,
            width: width,
            height: height,
            bytesPerRow: bytesPerRow
          )
          result(coords)
        default:
          result(FlutterMethodNotImplemented)
        }
      }
    }

    return super.application(application, didFinishLaunchingWithOptions: launchOptions)
  }

  private func initLandmarker(controller: FlutterViewController) -> Bool {
    let key = controller.lookupKey(forAsset: "assets/models/hand_landmarker.task")
    guard let modelPath = Bundle.main.path(forResource: key, ofType: nil) else {
      return false
    }
    do {
      let options = HandLandmarkerOptions()
      options.baseOptions.modelAssetPath = modelPath
      options.runningMode = .image
      options.numHands = 1
      options.minHandDetectionConfidence = 0.5
      options.minHandPresenceConfidence = 0.5
      options.minTrackingConfidence = 0.5
      handLandmarker = try HandLandmarker(options: options)
      return true
    } catch {
      return false
    }
  }

  private func detectHand(data: Data, width: Int, height: Int, bytesPerRow: Int) -> [Double]? {
    guard let landmarker = handLandmarker else { return nil }
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo(
      rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
    )
    guard let provider = CGDataProvider(data: data as CFData),
          let cgImage = CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo,
            provider: provider,
            decode: nil,
            shouldInterpolate: false,
            intent: .defaultIntent
          ) else {
      return nil
    }

    let uiImage = UIImage(cgImage: cgImage)
    do {
      let mpImage = try MPImage(uiImage: uiImage)
      let res = try landmarker.detect(image: mpImage)
      guard let hand = res.landmarks.first, hand.count == 21 else {
        return nil
      }
      var flat: [Double] = []
      flat.reserveCapacity(63)
      for lm in hand {
        flat.append(Double(lm.x))
        flat.append(Double(lm.y))
        flat.append(Double(lm.z))
      }
      return flat
    } catch {
      return nil
    }
  }
}
