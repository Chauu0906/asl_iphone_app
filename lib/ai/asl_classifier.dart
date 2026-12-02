import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'asl_features.dart';

class AslPrediction {
  final String label;
  final double confidence;
  final List<MapEntry<String, double>> top3;

  const AslPrediction({
    required this.label,
    required this.confidence,
    required this.top3,
  });
}

/// Bộ suy luận AI Offline sử dụng TFLite trực tiếp trên chip điện thoại.
class AslClassifier {
  Interpreter? _lettersInterpreter;
  List<String> _letterLabels = [];
  bool _isReady = false;
  String _statusMessage = 'Đang khởi tạo AI...';

  bool get isReady => _isReady;
  int get letterCount => _letterLabels.length;
  String get statusMessage => _statusMessage;

  Future<void> load() async {
    try {
      final labelsRaw = await rootBundle.loadString(
        'assets/models/letters_labels.json',
      );
      final List<dynamic> decoded = jsonDecode(labelsRaw);
      _letterLabels = decoded.map((e) => e.toString()).toList();

      _lettersInterpreter = await Interpreter.fromAsset(
        'assets/models/asl_letters.tflite',
      );
      _isReady = true;
      _statusMessage = 'AI Offline: ${_letterLabels.length} chữ/số';
    } catch (e) {
      _isReady = false;
      _statusMessage = 'Lỗi nạp AI: $e';
    }
  }

  /// Dự đoán chữ cái/số từ 21 điểm khớp tay (63 số x, y, z).
  AslPrediction? predictFromLandmarks(List<double> rawLandmarks) {
    if (!_isReady || _lettersInterpreter == null || _letterLabels.isEmpty) {
      return null;
    }
    final normalized = AslFeatures.normalize(rawLandmarks);
    final features = AslFeatures.poseFeatures(normalized);
    return predictFromFeatures(features);
  }

  /// Dự đoán trực tiếp từ vector 385 đặc trưng.
  AslPrediction? predictFromFeatures(Float32List features) {
    if (!_isReady || _lettersInterpreter == null || _letterLabels.isEmpty) {
      return null;
    }
    final input = [features.toList()];
    final output = List.generate(
      1,
      (_) => List<double>.filled(_letterLabels.length, 0.0),
    );

    _lettersInterpreter!.run(input, output);
    final probs = output[0];

    final entries = <MapEntry<String, double>>[];
    for (int i = 0; i < _letterLabels.length; i++) {
      entries.add(MapEntry(_letterLabels[i], probs[i]));
    }
    entries.sort((a, b) => b.value.compareTo(a.value));

    return AslPrediction(
      label: entries.first.key,
      confidence: entries.first.value,
      top3: entries.take(3).toList(),
    );
  }

  void dispose() {
    _lettersInterpreter?.close();
    _lettersInterpreter = null;
    _isReady = false;
  }
}
