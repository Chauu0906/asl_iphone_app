import 'dart:io';
import 'package:camera/camera.dart';
import 'package:flutter/services.dart';

/// Cầu nối gọi MediaPipe Hand Landmarker chạy native trực tiếp trên chip iPhone.
class HandLandmarkerService {
  static const MethodChannel _channel = MethodChannel(
    'com.aslmobile/hand_landmarker',
  );

  bool _isReady = false;
  String _status = 'Chưa khởi tạo MediaPipe';

  bool get isReady => _isReady;
  String get status => _status;

  Future<bool> init() async {
    if (!Platform.isIOS) {
      _status = 'MediaPipe Native hiện cấu hình cho iOS';
      return false;
    }
    try {
      final ok = await _channel.invokeMethod<bool>('init');
      _isReady = ok == true;
      _status = _isReady ? 'MediaPipe iOS sẵn sàng' : 'Không nạp được MediaPipe';
      return _isReady;
    } catch (e) {
      _isReady = false;
      _status = 'Lỗi MediaPipe: $e';
      return false;
    }
  }

  /// Gửi 1 khung hình BGRA8888 từ camera iOS sang Swift để lấy 21 điểm khớp tay (63 số).
  Future<List<double>?> detectFromCameraImage(
    CameraImage image,
    int rotation,
  ) async {
    if (!_isReady || !Platform.isIOS || image.planes.isEmpty) return null;
    try {
      final plane = image.planes.first;
      final result = await _channel.invokeMethod<List<dynamic>>('detect', {
        'bytes': plane.bytes,
        'width': image.width,
        'height': image.height,
        'bytesPerRow': plane.bytesPerRow,
        'rotation': rotation,
      });
      if (result == null || result.length < 63) return null;
      return result.map((e) => (e as num).toDouble()).toList();
    } catch (_) {
      return null;
    }
  }
}
