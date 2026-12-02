import 'dart:math' as math;
import 'dart:typed_data';

/// Chuyển đổi 100% công thức từ ai/normalizer.py và ai/features.py sang Dart.
/// Đầu vào: 21 điểm khớp bàn tay (63 giá trị x, y, z).
/// Đầu ra: Vector 385 đặc trưng (float32) khớp chính xác với asl_letters.tflite.
class AslFeatures {
  static const int numLandmarks = 21;
  static const int landmarkDim = 63;
  static const int staticFeatureDim = 385;

  static const List<List<int>> _chains = [
    [0, 1, 2, 3, 4],
    [0, 5, 6, 7, 8],
    [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16],
    [0, 17, 18, 19, 20],
  ];

  static const List<List<int>> _fingerGroups = [
    [5, 9, 13, 17], // bases (MCP)
    [6, 10, 14, 18], // mids (PIP)
    [7, 11, 15, 19], // dips
    [8, 12, 16, 20], // tips
  ];

  /// Chuẩn hóa 21 điểm (63 số) lấy cổ tay (landmark 0) làm gốc và co giãn theo cỡ tay.
  static Float32List normalize(List<double> rawLandmarks) {
    if (rawLandmarks.length < landmarkDim) {
      return Float32List(landmarkDim);
    }
    final wx = rawLandmarks[0];
    final wy = rawLandmarks[1];
    final wz = rawLandmarks[2];

    final rel = Float32List(landmarkDim);
    double maxScale = 0.0;
    for (int i = 0; i < numLandmarks; i++) {
      final dx = rawLandmarks[i * 3] - wx;
      final dy = rawLandmarks[i * 3 + 1] - wy;
      final dz = rawLandmarks[i * 3 + 2] - wz;
      rel[i * 3] = dx;
      rel[i * 3 + 1] = dy;
      rel[i * 3 + 2] = dz;
      final n2d = math.sqrt(dx * dx + dy * dy);
      if (n2d > maxScale) maxScale = n2d;
    }
    final scale = maxScale < 1e-6 ? 1.0 : maxScale;
    for (int i = 0; i < landmarkDim; i++) {
      rel[i] = rel[i] / scale;
    }
    return rel;
  }

  /// Trích xuất đúng 385 đặc trưng từ 63 tọa độ đã chuẩn hóa:
  /// 63 tọa độ + 210 khoảng cách 2D + 15 cosin góc khớp + 97 đặc trưng 3D ngón cái.
  static Float32List poseFeatures(Float32List coords) {
    final out = Float32List(staticFeatureDim);
    int idx = 0;

    // 1. 63 tọa độ chuẩn hóa
    for (int i = 0; i < landmarkDim; i++) {
      out[idx++] = coords[i];
    }

    // 2. 210 khoảng cách 2D giữa mọi cặp khớp (i < j)
    for (int i = 0; i < numLandmarks; i++) {
      final xi = coords[i * 3];
      final yi = coords[i * 3 + 1];
      for (int j = i + 1; j < numLandmarks; j++) {
        final dx = xi - coords[j * 3];
        final dy = yi - coords[j * 3 + 1];
        out[idx++] = math.sqrt(dx * dx + dy * dy);
      }
    }

    // 3. 15 cosin góc gập khớp ngón tay (3D)
    for (final chain in _chains) {
      for (int k = 1; k <= 3; k++) {
        final iPrev = chain[k - 1] * 3;
        final iCurr = chain[k] * 3;
        final iNext = chain[k + 1] * 3;

        final ax = coords[iPrev] - coords[iCurr];
        final ay = coords[iPrev + 1] - coords[iCurr + 1];
        final az = coords[iPrev + 2] - coords[iCurr + 2];

        final bx = coords[iNext] - coords[iCurr];
        final by = coords[iNext + 1] - coords[iCurr + 1];
        final bz = coords[iNext + 2] - coords[iCurr + 2];

        final na = math.sqrt(ax * ax + ay * ay + az * az);
        final nb = math.sqrt(bx * bx + by * by + bz * bz);
        final dot = ax * bx + ay * by + az * bz;
        out[idx++] = dot / (na * nb + 1e-6);
      }
    }

    // 4. 97 đặc trưng 3D ngón cái trong hệ lòng bàn tay (_palm_frame)
    final p = _palmFrame(coords);
    final tipX = p[4 * 3];
    final tipY = p[4 * 3 + 1];
    final tipZ = p[4 * 3 + 2];

    // 9 giá trị: p[2], p[3], p[4]
    for (final j in [2, 3, 4]) {
      out[idx++] = p[j * 3];
      out[idx++] = p[j * 3 + 1];
      out[idx++] = p[j * 3 + 2];
    }

    // 48 giá trị vector (tip - p[j]) + lưu lại để tính 16 chuẩn độ dài
    final norms = Float32List(16);
    int nIdx = 0;
    for (final group in _fingerGroups) {
      for (final j in group) {
        final vx = tipX - p[j * 3];
        final vy = tipY - p[j * 3 + 1];
        final vz = tipZ - p[j * 3 + 2];
        out[idx++] = vx;
        out[idx++] = vy;
        out[idx++] = vz;
        norms[nIdx++] = math.sqrt(vx * vx + vy * vy + vz * vz);
      }
    }

    // 16 giá trị độ dài của 16 vector trên
    for (int i = 0; i < 16; i++) {
      out[idx++] = norms[i];
    }

    // 24 giá trị: tọa độ p[j] của tips (8,12,16,20) và mids (6,10,14,18)
    for (final group in [
      [8, 12, 16, 20],
      [6, 10, 14, 18],
    ]) {
      for (final j in group) {
        out[idx++] = p[j * 3];
        out[idx++] = p[j * 3 + 1];
        out[idx++] = p[j * 3 + 2];
      }
    }

    return out;
  }

  static Float32List _palmFrame(Float32List pts) {
    final wx = pts[0];
    final wy = pts[1];

    double vx = pts[9 * 3] - wx;
    double vy = pts[9 * 3 + 1] - wy;
    final vNorm = math.sqrt(vx * vx + vy * vy) + 1e-6;
    vx /= vNorm;
    vy /= vNorm;

    double ux = pts[17 * 3] - pts[5 * 3];
    double uy = pts[17 * 3 + 1] - pts[5 * 3 + 1];
    final uvDot = ux * vx + uy * vy;
    ux -= uvDot * vx;
    uy -= uvDot * vy;
    final uNorm = math.sqrt(ux * ux + uy * uy) + 1e-6;
    ux /= uNorm;
    uy /= uNorm;

    final pu = Float32List(numLandmarks);
    final pv = Float32List(numLandmarks);
    for (int i = 0; i < numLandmarks; i++) {
      final rx = pts[i * 3] - wx;
      final ry = pts[i * 3 + 1] - wy;
      pu[i] = rx * ux + ry * uy;
      pv[i] = rx * vx + ry * vy;
    }

    final flip = pu[2] < 0 ? -1.0 : 1.0;
    final out = Float32List(landmarkDim);
    for (int i = 0; i < numLandmarks; i++) {
      out[i * 3] = pu[i] * flip;
      out[i * 3 + 1] = pv[i];
      out[i * 3 + 2] = pts[i * 3 + 2];
    }
    return out;
  }
}
