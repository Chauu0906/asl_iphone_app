import 'dart:collection';
import 'dart:io';
import 'dart:math' as math;
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter_tts/flutter_tts.dart';
import 'package:permission_handler/permission_handler.dart';
import 'ai/asl_classifier.dart';
import 'ai/hand_landmarker_service.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const AslApp());
}

class AslApp extends StatelessWidget {
  const AslApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'ASL Translator Offline',
      debugShowCheckedModeBanner: false,
      theme: ThemeData.dark().copyWith(
        scaffoldBackgroundColor: const Color(0xFF0F172A),
        colorScheme: const ColorScheme.dark(
          primary: Color(0xFF3B82F6),
          secondary: Color(0xFF22C55E),
          surface: Color(0xFF1E293B),
        ),
      ),
      home: const TranslatorHomePage(),
    );
  }
}

class TranslatorHomePage extends StatefulWidget {
  const TranslatorHomePage({super.key});

  @override
  State<TranslatorHomePage> createState() => _TranslatorHomePageState();
}

class _TranslatorHomePageState extends State<TranslatorHomePage> {
  final AslClassifier _classifier = AslClassifier();
  final HandLandmarkerService _handLandmarker = HandLandmarkerService();
  final FlutterTts _tts = FlutterTts();

  List<CameraDescription> _cameras = [];
  CameraController? _cameraController;
  int _cameraIdx = 0;
  bool _cameraReady = false;
  String _cameraError = '';

  // Luồng xử lý thời gian thực
  bool _isProcessingFrame = false;
  DateTime _lastFrameTime = DateTime.fromMillisecondsSinceEpoch(0);
  final Queue<String> _recentLabels = Queue<String>();
  String? _holdingLabel;
  DateTime? _holdStartTime;
  DateTime _lastCommitTime = DateTime.fromMillisecondsSinceEpoch(0);
  static const int _holdDurationMs = 750;
  static const int _cooldownMs = 1100;

  String _mode = 'letters';
  String _predLabel = '—';
  double _predConf = 0.0;
  double _holdProgress = 0.0;
  bool _handDetected = false;
  String _hint = 'Đưa bàn tay vào khung hình để nhận diện offline';
  String _sentence = '';
  bool _autoSpeak = true;

  @override
  void initState() {
    super.initState();
    _initAll();
  }

  Future<void> _initAll() async {
    await _tts.setLanguage('en-US');
    await _tts.setSpeechRate(0.48);
    await _classifier.load();
    await _handLandmarker.init();
    if (mounted) setState(() {});
    await _initCamera();
  }

  Future<void> _initCamera() async {
    try {
      final status = await Permission.camera.request();
      if (!status.isGranted) {
        if (mounted) {
          setState(() => _cameraError = 'Chưa được cấp quyền Camera');
        }
        return;
      }
      _cameras = await availableCameras();
      if (_cameras.isEmpty) {
        if (mounted) {
          setState(() => _cameraError = 'Không tìm thấy camera trên thiết bị');
        }
        return;
      }
      _cameraIdx = _cameras.indexWhere(
        (c) => c.lensDirection == CameraLensDirection.front,
      );
      if (_cameraIdx < 0) _cameraIdx = 0;
      await _startCamera(_cameras[_cameraIdx]);
    } catch (e) {
      if (mounted) {
        setState(() => _cameraError = 'Lỗi mở camera: $e');
      }
    }
  }

  Future<void> _startCamera(CameraDescription cam) async {
    try {
      if (_cameraController != null &&
          _cameraController!.value.isStreamingImages) {
        await _cameraController!.stopImageStream();
      }
    } catch (_) {}
    await _cameraController?.dispose();

    final ctrl = CameraController(
      cam,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: Platform.isIOS
          ? ImageFormatGroup.bgra8888
          : ImageFormatGroup.yuv420,
    );
    await ctrl.initialize();
    if (!mounted) {
      await ctrl.dispose();
      return;
    }

    if (Platform.isIOS && _handLandmarker.isReady) {
      await ctrl.startImageStream((image) => _onCameraFrame(image, cam));
    }

    setState(() {
      _cameraController = ctrl;
      _cameraReady = true;
      _cameraError = '';
    });
  }

  Future<void> _onCameraFrame(CameraImage image, CameraDescription cam) async {
    if (_mode != 'letters' || !_classifier.isReady) return;
    final now = DateTime.now();
    if (_isProcessingFrame ||
        now.difference(_lastFrameTime).inMilliseconds < 110) {
      return;
    }
    _isProcessingFrame = true;
    _lastFrameTime = now;

    try {
      final landmarks = await _handLandmarker.detectFromCameraImage(
        image,
        cam.sensorOrientation,
      );
      if (!mounted) return;

      if (landmarks == null) {
        _resetHold();
        if (_handDetected) {
          setState(() {
            _handDetected = false;
            _predLabel = '—';
            _predConf = 0.0;
            _holdProgress = 0.0;
            _hint = 'Đưa bàn tay vào khung hình...';
          });
        }
        return;
      }

      final pred = _classifier.predictFromLandmarks(landmarks);
      if (pred == null) return;

      // Làm mượt nhãn bằng cửa sổ 5 khung hình gần nhất
      _recentLabels.addLast(pred.label);
      if (_recentLabels.length > 5) _recentLabels.removeFirst();

      final counts = <String, int>{};
      for (final l in _recentLabels) {
        counts[l] = (counts[l] ?? 0) + 1;
      }
      final smoothLabel = counts.entries
          .reduce((a, b) => a.value >= b.value ? a : b)
          .key;

      double progress = 0.0;
      if (pred.confidence >= 0.65 &&
          now.difference(_lastCommitTime).inMilliseconds >= _cooldownMs) {
        if (_holdingLabel == smoothLabel && _holdStartTime != null) {
          final elapsed = now.difference(_holdStartTime!).inMilliseconds;
          progress = (elapsed / _holdDurationMs).clamp(0.0, 1.0);
          if (elapsed >= _holdDurationMs) {
            _commitLabel(smoothLabel);
            _lastCommitTime = now;
            _resetHold();
            progress = 0.0;
          }
        } else {
          _holdingLabel = smoothLabel;
          _holdStartTime = now;
        }
      } else {
        _resetHold();
      }

      setState(() {
        _handDetected = true;
        _predLabel = smoothLabel;
        _predConf = pred.confidence;
        _holdProgress = progress;
        _hint =
            'Top: ${pred.top3.map((e) => '${e.key} ${(e.value * 100).toStringAsFixed(0)}%').join(' · ')}';
      });
    } finally {
      _isProcessingFrame = false;
    }
  }

  void _resetHold() {
    _holdingLabel = null;
    _holdStartTime = null;
  }

  void _commitLabel(String label) {
    setState(() {
      _sentence += label;
    });
    if (_autoSpeak) {
      _speak(label);
    }
  }

  Future<void> _flipCamera() async {
    if (_cameras.length < 2) return;
    _cameraIdx = (_cameraIdx + 1) % _cameras.length;
    await _startCamera(_cameras[_cameraIdx]);
  }

  void _runOfflineSelfTest() {
    if (!_classifier.isReady) {
      setState(() => _hint = _classifier.statusMessage);
      return;
    }
    final rng = math.Random();
    final dummyLandmarks = List<double>.generate(63, (_) => rng.nextDouble());
    final pred = _classifier.predictFromLandmarks(dummyLandmarks);
    if (pred != null) {
      setState(() {
        _predLabel = pred.label;
        _predConf = pred.confidence;
        _holdProgress = 1.0;
        _hint =
            'Test TFLite OK! Top: ${pred.top3.map((e) => '${e.key} ${(e.value * 100).toStringAsFixed(0)}%').join(' · ')}';
      });
    }
  }

  Future<void> _speak(String text) async {
    if (text.trim().isEmpty) return;
    await _tts.stop();
    await _tts.speak(text);
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _classifier.dispose();
    _tts.stop();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  const Text(
                    '🤟 ASL Translator',
                    style: TextStyle(fontSize: 18, fontWeight: FontWeight.w800),
                  ),
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 10,
                      vertical: 4,
                    ),
                    decoration: BoxDecoration(
                      color: const Color(0xFF1E293B),
                      borderRadius: BorderRadius.circular(999),
                    ),
                    child: Text(
                      _classifier.statusMessage,
                      style: TextStyle(
                        fontSize: 11,
                        color: _classifier.isReady
                            ? const Color(0xFF22C55E)
                            : Colors.amber,
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 10),

              Container(
                padding: const EdgeInsets.all(4),
                decoration: BoxDecoration(
                  color: const Color(0xFF1E293B),
                  borderRadius: BorderRadius.circular(12),
                ),
                child: Row(
                  children: [
                    _modeButton('letters', '🔤 Chữ cái & Số'),
                    const SizedBox(width: 6),
                    _modeButton('phrases', '🧍 Cụm từ'),
                  ],
                ),
              ),
              const SizedBox(height: 10),

              ClipRRect(
                borderRadius: BorderRadius.circular(16),
                child: AspectRatio(
                  aspectRatio: 4 / 3,
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      if (_cameraReady && _cameraController != null)
                        CameraPreview(_cameraController!)
                      else
                        Container(
                          color: Colors.black,
                          alignment: Alignment.center,
                          padding: const EdgeInsets.all(16),
                          child: Text(
                            _cameraError.isNotEmpty
                                ? _cameraError
                                : 'Đang khởi động camera...',
                            textAlign: TextAlign.center,
                            style: const TextStyle(color: Colors.white70),
                          ),
                        ),
                      Positioned(
                        left: 8,
                        top: 8,
                        child: Container(
                          padding: const EdgeInsets.symmetric(
                            horizontal: 8,
                            vertical: 4,
                          ),
                          decoration: BoxDecoration(
                            color: const Color(0xCC0F172A),
                            borderRadius: BorderRadius.circular(999),
                          ),
                          child: Text(
                            _handDetected ? '✋ Đã thấy tay' : '👀 Đang tìm tay',
                            style: TextStyle(
                              fontSize: 11,
                              color: _handDetected
                                  ? const Color(0xFF22C55E)
                                  : Colors.white70,
                            ),
                          ),
                        ),
                      ),
                      Positioned(
                        right: 8,
                        bottom: 8,
                        child: Row(
                          children: [
                            _camChip('🧪 Test AI', _runOfflineSelfTest),
                            const SizedBox(width: 6),
                            _camChip('🔄 Đổi cam', _flipCamera),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
              ),
              const SizedBox(height: 10),

              Container(
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: const Color(0xFF1E293B),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        Text(
                          _predLabel,
                          style: const TextStyle(
                            fontSize: 34,
                            fontWeight: FontWeight.w800,
                          ),
                        ),
                        Text(
                          '${(_predConf * 100).toStringAsFixed(0)}%',
                          style: const TextStyle(
                            fontSize: 16,
                            fontWeight: FontWeight.w700,
                            color: Color(0xFF22C55E),
                          ),
                        ),
                      ],
                    ),
                    const SizedBox(height: 8),
                    ClipRRect(
                      borderRadius: BorderRadius.circular(999),
                      child: LinearProgressIndicator(
                        value: _holdProgress,
                        minHeight: 7,
                        backgroundColor: const Color(0xFF334155),
                        color: const Color(0xFF3B82F6),
                      ),
                    ),
                    const SizedBox(height: 8),
                    Text(
                      _hint,
                      style: const TextStyle(
                        fontSize: 12,
                        color: Color(0xFF94A3B8),
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(height: 10),

              Container(
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: const Color(0xFF1E293B),
                  borderRadius: BorderRadius.circular(14),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: [
                        const Text(
                          'CÂU ĐANG GHÉP',
                          style: TextStyle(
                            fontSize: 12,
                            fontWeight: FontWeight.w700,
                            color: Color(0xFF94A3B8),
                          ),
                        ),
                        Row(
                          children: [
                            const Text(
                              'Tự đọc',
                              style: TextStyle(
                                fontSize: 12,
                                color: Color(0xFF94A3B8),
                              ),
                            ),
                            Switch(
                              value: _autoSpeak,
                              onChanged: (v) => setState(() => _autoSpeak = v),
                            ),
                          ],
                        ),
                      ],
                    ),
                    Container(
                      constraints: const BoxConstraints(minHeight: 48),
                      padding: const EdgeInsets.all(10),
                      decoration: BoxDecoration(
                        color: const Color(0xFF0F172A),
                        borderRadius: BorderRadius.circular(10),
                        border: Border.all(color: const Color(0xFF334155)),
                      ),
                      child: Text(
                        _sentence.isEmpty ? 'Chưa có nội dung...' : _sentence,
                        style: TextStyle(
                          fontSize: 18,
                          fontWeight: FontWeight.w700,
                          color: _sentence.isEmpty
                              ? Colors.white38
                              : Colors.white,
                        ),
                      ),
                    ),
                    const SizedBox(height: 10),
                    GridView.count(
                      crossAxisCount: 2,
                      shrinkWrap: true,
                      physics: const NeverScrollableScrollPhysics(),
                      mainAxisSpacing: 8,
                      crossAxisSpacing: 8,
                      childAspectRatio: 3.1,
                      children: [
                        ElevatedButton(
                          style: ElevatedButton.styleFrom(
                            backgroundColor: const Color(0xFF22C55E),
                            foregroundColor: const Color(0xFF052E16),
                          ),
                          onPressed: () => _speak(_sentence),
                          child: const Text(
                            '🔊 Phát cả câu',
                            style: TextStyle(fontWeight: FontWeight.w700),
                          ),
                        ),
                        ElevatedButton(
                          style: ElevatedButton.styleFrom(
                            backgroundColor: const Color(0xFF334155),
                          ),
                          onPressed: () => setState(() {
                            if (_sentence.isNotEmpty &&
                                !_sentence.endsWith(' ')) {
                              _sentence += ' ';
                            }
                          }),
                          child: const Text('␣ Dấu cách'),
                        ),
                        ElevatedButton(
                          style: ElevatedButton.styleFrom(
                            backgroundColor: const Color(0xFF334155),
                          ),
                          onPressed: () => setState(() {
                            if (_sentence.isNotEmpty) {
                              _sentence = _sentence.substring(
                                0,
                                _sentence.length - 1,
                              );
                            }
                          }),
                          child: const Text('⌫ Xóa 1 ký tự'),
                        ),
                        ElevatedButton(
                          style: ElevatedButton.styleFrom(
                            backgroundColor: const Color(0xFFEF4444),
                          ),
                          onPressed: () => setState(() => _sentence = ''),
                          child: const Text('🗑 Xóa hết'),
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _modeButton(String value, String label) {
    final active = _mode == value;
    return Expanded(
      child: GestureDetector(
        onTap: () => setState(() {
          _mode = value;
          _predLabel = '—';
          _predConf = 0.0;
          _holdProgress = 0.0;
          _resetHold();
        }),
        child: Container(
          padding: const EdgeInsets.symmetric(vertical: 10),
          decoration: BoxDecoration(
            color: active ? const Color(0xFF3B82F6) : Colors.transparent,
            borderRadius: BorderRadius.circular(9),
          ),
          alignment: Alignment.center,
          child: Text(
            label,
            style: TextStyle(
              fontWeight: FontWeight.w700,
              color: active ? Colors.white : const Color(0xFF94A3B8),
            ),
          ),
        ),
      ),
    );
  }

  Widget _camChip(String label, VoidCallback onTap) {
    return GestureDetector(
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
        decoration: BoxDecoration(
          color: const Color(0xCC0F172A),
          borderRadius: BorderRadius.circular(999),
        ),
        child: Text(
          label,
          style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
        ),
      ),
    );
  }
}
