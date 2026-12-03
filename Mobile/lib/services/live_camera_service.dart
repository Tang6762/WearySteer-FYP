import 'dart:async';
import 'dart:collection';
import 'dart:io' show Platform;
import 'dart:math';
import 'dart:typed_data';
import 'dart:ui' show Offset, Rect, Size;

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart' show ValueNotifier;
import 'package:flutter/services.dart';
import 'package:google_mlkit_commons/google_mlkit_commons.dart';
import 'package:google_mlkit_face_mesh_detection/google_mlkit_face_mesh_detection.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';

import '../models/fatigue_sample.dart';
import '../models/perf_stats.dart';
import 'drowsiness_classifier.dart';

/// Opens the front camera, extracts EAR / MAR / shoulder-slump from each
/// frame (same formulas as wearysteer_common.py) and feeds them to the
/// TFLite model. Emits one FatigueSample per analysed frame on [stream], and
/// one PerfStats (FPS / latency / state / confidence) per analysed frame on
/// [perfStream] -- including frames where no face was found.
///
/// Besides the model's MSFI, each sample carries real per-modality scores:
/// face (EAR / PERCLOS / MAR), head pose (pitch / yaw) and posture (slump).
class LiveCameraService {
  // Landmark indices — identical to wearysteer_common.py
  static const _leftEye = [362, 385, 387, 263, 373, 380];
  static const _rightEye = [33, 160, 158, 133, 153, 144];
  static const _mouth = [61, 81, 13, 312, 317, 14, 87, 178];

  // Landmarks used for head pose (468-point face mesh).
  static const _lmForehead = 10;
  static const _lmChin = 152;
  static const _lmCheekA = 234; // one side of the face
  static const _lmCheekB = 454; // the other side

  // up to ~10 analyses per second (pipeline speed permitting)
  static const _minGap = Duration(milliseconds: 100);
  static const _smoothing = 4; // average the last N probability vectors (small = fast reaction)

  // ---- per-modality scoring (display only; the alarm still follows the model's MSFI)
  // PERCLOS: share of frames in the last _perclosWindowMs where EAR < _earClosed.
  static const _earClosed = 0.20;
  static const _perclosWindowMs = 30000;
  static const _perclosFull = 0.30; // PERCLOS at which the eye score hits 100
  static const _earOpen = 0.30; // EAR at/above this adds nothing to the eye score
  static const _earShut = 0.15; // EAR at/below this gives full eye score
  static const _marYawn = 0.60; // MAR at which the yawn score hits 100
  // Head pose. If an angle moves the wrong way, flip its sign. If the neutral
  // pitch does not read ~0 when you look straight at the camera, set _pitchOffset.
  static const _pitchSign = 1.0;
  static const _yawSign = 1.0;
  static const _pitchOffset = 0.0;
  static const _pitchFull = 30.0; // degrees of pitch that gives pose score 100
  static const _yawFull = 45.0; // degrees of yaw that gives pose score 100
  static const _poseEma = 0.3; // angle smoothing (higher = snappier)
  // Posture: same slump statistics the classifier is normalised with.
  static const _slumpMean = 0.2780;
  static const _slumpStd = 0.0724;

  // Class order assumed to match CLASS_NAMES in the Python training code.
  static const _states = [
    DriverState.alert,
    DriverState.lowVigilance,
    DriverState.drowsy,
  ];

  static const _orientations = {
    DeviceOrientation.portraitUp: 0,
    DeviceOrientation.landscapeLeft: 90,
    DeviceOrientation.portraitDown: 180,
    DeviceOrientation.landscapeRight: 270,
  };

  CameraController? controller;
  CameraDescription? _camera;

  final FaceMeshDetector _faceMesh =
  FaceMeshDetector(option: FaceMeshDetectorOptions.faceMesh);
  final PoseDetector _pose =
  PoseDetector(options: PoseDetectorOptions(mode: PoseDetectionMode.stream));
  final DrowsinessClassifier _classifier = DrowsinessClassifier();

  final StreamController<FatigueSample> _out =
  StreamController<FatigueSample>.broadcast();
  final StreamController<PerfStats> _perfOut =
  StreamController<PerfStats>.broadcast();
  final Queue<List<double>> _recent = Queue();

  // Rolling window of (time, eyes closed?) for PERCLOS, and smoothed head angles.
  final Queue<_EyeSample> _eyeWindow = Queue();
  double? _pitchS;
  double? _yawS;

  // Monotonic clock + rolling timestamp windows for FPS.
  final Stopwatch _clock = Stopwatch()..start();
  final Queue<int> _camTicks = Queue(); // every frame the camera delivers
  final Queue<int> _anaTicks = Queue(); // every frame we actually analyse

  bool _busy = false;
  DateTime _last = DateTime.fromMillisecondsSinceEpoch(0);
  double _uprightHeight = 1;

  // --- crop-before-analysis: run the face mesh on a window around the last known face
  static const _cropMargin = 2.2; // crop side = face size * this
  static const _cropMinSide = 160.0; // never crop smaller than this (upright px)
  static const _cropMaxFraction = 0.85; // crop would be ~whole frame -> skip cropping
  // Every Nth analysed frame is a full-frame scan, so a face that has come closer than
  // the one being tracked (outside the crop) is noticed.
  static const _fullScanEvery = 8;
  int _sinceFullScan = 0;
  Rect? _lastFaceUpright; // last face box, full-frame upright pixels
  int _rotation = 0; // rotation handed to ML Kit for the current frame

  // Last valid shoulder-slump reading. If the pose briefly drops out we reuse it for
  // up to _slumpHoldMs; beyond that the frame is skipped (never fed a fake 0.0).
  static const _slumpHoldMs = 2000;
  double? _lastSlump;
  int _lastSlumpMs = 0;
  double _uprightWidth = 1;

  /// Face box in 0-1 preview coordinates (mirrored for the front camera). null = no face.
  final ValueNotifier<Rect?> faceRect = ValueNotifier<Rect?>(null);
  // Flip to false if the follow-zoom pans the wrong way horizontally.
  static const _mirrorFront = true;

  Stream<FatigueSample> get stream => _out.stream;
  Stream<PerfStats> get perfStream => _perfOut.stream;

  Future<void> initialize() async {
    final cameras = await availableCameras();
    if (cameras.isEmpty) {
      throw CameraException('noCamerasFound', 'No cameras available on this device.');
    }
    _camera = cameras.firstWhere(
          (c) => c.lensDirection == CameraLensDirection.front,
      orElse: () => cameras.first,
    );

    controller = CameraController(
      _camera!,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.nv21, // required by ML Kit on Android
    );
    await controller!.initialize();
    await _classifier.load();
  }

  Future<void> start() async {
    final c = controller;
    if (c == null || c.value.isStreamingImages) return;
    await c.startImageStream(_onFrame);
  }

  Future<void> stop() async {
    final c = controller;
    if (c == null || !c.value.isStreamingImages) return;
    await c.stopImageStream();
    _camTicks.clear();
    _anaTicks.clear();
    faceRect.value = null;
  }

  void reset() {
    _recent.clear();
    _eyeWindow.clear();
    _pitchS = null;
    _yawS = null;
    _lastFaceUpright = null;
    _lastSlump = null;
  }

  // ------------------------------------------------------------- fps helpers

  /// Records "now" in [q] and drops entries older than 1 s.
  void _tick(Queue<int> q) {
    q.addLast(_clock.elapsedMilliseconds);
    _rate(q);
  }

  /// Number of entries in the last second == events per second.
  double _rate(Queue<int> q) {
    final now = _clock.elapsedMilliseconds;
    while (q.isNotEmpty && now - q.first > 1000) {
      q.removeFirst();
    }
    return q.length.toDouble();
  }

  void _emitPerf(
      Stopwatch total, {
        required bool face,
        double modelMs = 0,
        DriverState state = DriverState.noFace,
        double confidence = 0,
      }) {
    if (_perfOut.isClosed) return;
    _tick(_anaTicks);
    _perfOut.add(PerfStats(
      modelMs: modelMs,
      pipelineMs: total.elapsedMicroseconds / 1000.0,
      fps: _rate(_anaTicks),
      camFps: _rate(_camTicks),
      faceDetected: face,
      state: state,
      confidence: confidence,
    ));
  }

  // ---------------------------------------------------------------- frames

  Future<void> _onFrame(CameraImage image) async {
    _tick(_camTicks); // count every camera frame, before any throttling
    if (_busy) return;
    final now = DateTime.now();
    if (now.difference(_last) < _minGap) return;
    _busy = true;
    _last = now;
    try {
      await _analyse(image);
    } catch (_) {
      // drop the frame on any ML Kit hiccup
    } finally {
      _busy = false;
    }
  }

  Future<void> _analyse(CameraImage image) async {
    final input = _toInputImage(image);
    if (input == null) return;

    final total = Stopwatch()..start(); // whole pipeline for this frame

    // --- face: EAR + MAR
    final det = await _detectFace(image, input);
    final meshes = det.meshes;
    if (meshes.isEmpty) {
      faceRect.value = null;
      _emitPerf(total, face: false); // no face this frame
      return;
    }
    final pts = {for (final p in meshes.first.points) p.index: p};
    if (pts.length < 400) {
      faceRect.value = null;
      _emitPerf(total, face: false);
      return;
    }

    final ear = (_ear(pts, _leftEye) + _ear(pts, _rightEye)) / 2.0;
    final mar = _mar(pts, _mouth);
    _publishFaceRect(meshes.first.boundingBox.shift(det.origin)); // back to full-frame coords

    // --- PERCLOS over a rolling window
    final nowMs = _clock.elapsedMilliseconds;
    _eyeWindow.addLast(_EyeSample(nowMs, ear < _earClosed));
    while (_eyeWindow.isNotEmpty && nowMs - _eyeWindow.first.ms > _perclosWindowMs) {
      _eyeWindow.removeFirst();
    }
    var closedFrames = 0;
    for (final e in _eyeWindow) {
      if (e.closed) closedFrames++;
    }
    final perclos = _eyeWindow.isEmpty ? 0.0 : closedFrames / _eyeWindow.length;

    // --- head pose (smoothed)
    final (pitchRaw, yawRaw) = _headPose(pts);
    final pitch = _pitchS = _pitchS == null ? pitchRaw : _pitchS! + (pitchRaw - _pitchS!) * _poseEma;
    final yaw = _yawS = _yawS == null ? yawRaw : _yawS! + (yawRaw - _yawS!) * _poseEma;

    // --- pose: shoulder slump = (mean shoulder y - nose y) / image height
    double? slump;
    final poses = await _pose.processImage(input);
    if (poses.isNotEmpty) {
      final lm = poses.first.landmarks;
      final nose = lm[PoseLandmarkType.nose];
      final ls = lm[PoseLandmarkType.leftShoulder];
      final rs = lm[PoseLandmarkType.rightShoulder];
      if (nose != null && ls != null && rs != null && _noseOnFace(nose)) {
        slump = (((ls.y + rs.y) / 2.0) - nose.y) / _uprightHeight;
        _lastSlump = slump;
        _lastSlumpMs = _clock.elapsedMilliseconds;
      }
    }

    // Pose missing this frame: hold the last good value briefly, otherwise skip.
    if (slump == null &&
        _lastSlump != null &&
        _clock.elapsedMilliseconds - _lastSlumpMs <= _slumpHoldMs) {
      slump = _lastSlump;
    }
    if (slump == null) {
      _emitPerf(total, face: false, state: DriverState.noPose);
      return;
    }

    // --- model (timed on its own)
    final model = Stopwatch()..start();
    final probs = _classifier.predict(ear, mar, slump); // [alert, low, drowsy]
    model.stop();

    _recent.addLast(probs);
    while (_recent.length > _smoothing) {
      _recent.removeFirst();
    }
    final avg = List<double>.filled(3, 0);
    for (final p in _recent) {
      for (var i = 0; i < 3; i++) {
        avg[i] += p[i] / _recent.length;
      }
    }

    // 0-100 fatigue index: low vigilance counts half, drowsy counts full
    final msfi = (100.0 * (0.5 * avg[1] + avg[2])).clamp(0.0, 100.0).toDouble();

    // Driver state + confidence = most likely class of the smoothed output
    var top = 0;
    for (var i = 1; i < 3; i++) {
      if (avg[i] > avg[top]) top = i;
    }

    if (!_out.isClosed) {
      _out.add(FatigueSample(
        timestamp: DateTime.now(),
        faceScore: _faceScore(ear, mar, perclos),
        poseScore: _poseScore(pitch, yaw),
        postureScore: _postureScore(slump),
        msfi: msfi,
        tier: FatigueSample.tierFor(msfi),
        ear: ear,
        mar: mar,
        perclos: perclos,
        pitch: pitch,
        yaw: yaw,
        slump: slump,
      ));
    }

    _emitPerf(
      total,
      face: true,
      modelMs: model.elapsedMicroseconds / 1000.0,
      state: _states[top],
      confidence: (avg[top] * 100.0).clamp(0.0, 100.0).toDouble(),
    );
  }

  // ------------------------------------------------------------ modality scores

  double _pct(double v) => v.clamp(0.0, 100.0).toDouble();

  /// Eye closure (PERCLOS + low EAR) or a yawn, whichever is worse.
  double _faceScore(double ear, double mar, double perclos) {
    final perclosScore = _pct(perclos / _perclosFull * 100.0);
    final earScore = _pct((_earOpen - ear) / (_earOpen - _earShut) * 100.0);
    final eyeScore = 0.6 * perclosScore + 0.4 * earScore;
    final yawnScore = _pct(mar / _marYawn * 100.0);
    return max(eyeScore, yawnScore);
  }

  /// How far the head is turned or tilted away from facing forward.
  double _poseScore(double pitch, double yaw) =>
      _pct(max(pitch.abs() / _pitchFull, yaw.abs() / _yawFull) * 100.0);

  /// 0 at a normal upright gap, 100 when the head has sunk well toward the shoulders.
  double _postureScore(double slump) =>
      _pct((_slumpMean + _slumpStd - slump) / (3 * _slumpStd) * 100.0);

  /// Pitch and yaw in degrees from the 3D face-mesh landmarks.
  (double, double) _headPose(Map<int, FaceMeshPoint> p) {
    double deg(double r) => r * 180.0 / pi;
    final a = p[_lmCheekA]!, b = p[_lmCheekB]!;
    final f = p[_lmForehead]!, c = p[_lmChin]!;
    final yaw = deg(atan2(b.z - a.z, b.x - a.x)) * _yawSign;
    final pitch = deg(atan2(c.z - f.z, c.y - f.y)) * _pitchSign - _pitchOffset;
    return (pitch, yaw);
  }

  // ------------------------------------------------------- crop before analysis

  /// Face mesh on a crop around the last known face when it is small/far away;
  /// otherwise (or if the face is lost inside the crop) on the full frame.
  /// [_Det.origin] is where the analysed image sits inside the full upright
  /// frame, so crop coordinates can be shifted back to full-frame coordinates.
  Future<_Det> _detectFace(CameraImage image, InputImage full) async {
    final up = _planCrop();
    if (up != null) {
      final crop = _cropFrame(image, up);
      if (crop != null) {
        final m = await _faceMesh.processImage(crop.input);
        if (m.isNotEmpty) {
          _sinceFullScan++;
          return _Det(_closest(m), crop.origin);
        }
        // face left the crop: fall through to a full-frame search on this frame
      }
    }
    final m = await _faceMesh.processImage(full);
    _sinceFullScan = 0;
    if (m.isEmpty) _lastFaceUpright = null;
    return _Det(_closest(m), Offset.zero);
  }

  /// Only the closest driver matters: the face with the largest box is the closest
  /// to the camera. Returns a list holding just that face (or empty).
  List<FaceMesh> _closest(List<FaceMesh> all) {
    if (all.length < 2) return all;
    var best = all.first;
    for (final m in all) {
      if (_area(m.boundingBox) > _area(best.boundingBox)) best = m;
    }
    return [best];
  }

  double _area(Rect r) => r.width * r.height;

  /// The pose detector returns one person; only trust it if its nose sits on the
  /// face we are tracking (otherwise it is probably someone else).
  bool _noseOnFace(PoseLandmark nose) {
    final f = _lastFaceUpright;
    if (f == null) return true;
    return f.inflate(f.width * 0.15).contains(Offset(nose.x, nose.y));
  }

  /// Square window (upright pixels) around the last face, or null = use full frame.
  Rect? _planCrop() {
    if (_sinceFullScan >= _fullScanEvery) return null; // periodic full-frame scan
    final f = _lastFaceUpright;
    if (f == null) return null;
    final minDim = min(_uprightWidth, _uprightHeight);
    final side = max(max(f.width, f.height) * _cropMargin, _cropMinSide);
    if (side >= _cropMaxFraction * minDim) return null; // face is big already
    final left = (f.center.dx - side / 2).clamp(0.0, _uprightWidth - side).toDouble();
    final top = (f.center.dy - side / 2).clamp(0.0, _uprightHeight - side).toDouble();
    return Rect.fromLTWH(left, top, side, side);
  }

  /// Cuts [up] (upright pixels) out of the NV21 buffer and wraps it for ML Kit.
  _Crop? _cropFrame(CameraImage image, Rect up) {
    final w = image.width, h = image.height;
    final raw = _uprightToRaw(up, w, h);

    // NV21 chroma is 2x2-subsampled and V/U are interleaved: keep everything even.
    var l = (raw.left.floor() ~/ 2) * 2;
    var t = (raw.top.floor() ~/ 2) * 2;
    var r = ((raw.right.ceil() + 1) ~/ 2) * 2;
    var b = ((raw.bottom.ceil() + 1) ~/ 2) * 2;
    l = max(0, l);
    t = max(0, t);
    r = min(w & ~1, r);
    b = min(h & ~1, b);
    final cw = r - l, ch = b - t;
    if (cw < 64 || ch < 64) return null;

    final plane = image.planes.first;
    final stride = plane.bytesPerRow;
    final src = plane.bytes;
    if (src.length < stride * h * 3 ~/ 2) return null;

    final out = Uint8List(cw * ch * 3 ~/ 2);
    for (var y = 0; y < ch; y++) {
      final s = (t + y) * stride + l;
      out.setRange(y * cw, y * cw + cw, src, s); // Y rows
    }
    final uvSrc = stride * h;
    final uvDst = cw * ch;
    for (var y = 0; y < ch ~/ 2; y++) {
      final s = uvSrc + (t ~/ 2 + y) * stride + l;
      out.setRange(uvDst + y * cw, uvDst + y * cw + cw, src, s); // interleaved VU rows
    }

    final rotation = InputImageRotationValue.fromRawValue(_rotation);
    if (rotation == null) return null;
    final origin =
        _rawToUpright(Rect.fromLTRB(l.toDouble(), t.toDouble(), r.toDouble(), b.toDouble()), w, h)
            .topLeft;
    return _Crop(
      InputImage.fromBytes(
        bytes: out,
        metadata: InputImageMetadata(
          size: Size(cw.toDouble(), ch.toDouble()),
          rotation: rotation,
          format: InputImageFormat.nv21,
          bytesPerRow: cw,
        ),
      ),
      origin,
    );
  }

  // Upright (what ML Kit reports) <-> raw sensor buffer, for rotation 0/90/180/270.
  Rect _uprightToRaw(Rect u, int w, int h) {
    Offset p(double x, double y) {
      switch (_rotation) {
        case 90:
          return Offset(y, h - x);
        case 180:
          return Offset(w - x, h - y);
        case 270:
          return Offset(w - y, x);
        default:
          return Offset(x, y);
      }
    }

    return Rect.fromPoints(p(u.left, u.top), p(u.right, u.bottom));
  }

  Rect _rawToUpright(Rect r, int w, int h) {
    Offset p(double x, double y) {
      switch (_rotation) {
        case 90:
          return Offset(h - y, x);
        case 180:
          return Offset(w - x, h - y);
        case 270:
          return Offset(y, w - x);
        default:
          return Offset(x, y);
      }
    }

    return Rect.fromPoints(p(r.left, r.top), p(r.right, r.bottom));
  }

  /// Converts ML Kit's pixel box (upright image space) to 0-1 preview space.
  void _publishFaceRect(Rect box) {
    _lastFaceUpright = box; // drives the next frame's crop
    if (_uprightWidth <= 1 || _uprightHeight <= 1) return;
    var l = (box.left / _uprightWidth).clamp(0.0, 1.0).toDouble();
    var r = (box.right / _uprightWidth).clamp(0.0, 1.0).toDouble();
    final t = (box.top / _uprightHeight).clamp(0.0, 1.0).toDouble();
    final b = (box.bottom / _uprightHeight).clamp(0.0, 1.0).toDouble();
    if (_mirrorFront && _camera?.lensDirection == CameraLensDirection.front) {
      final oldL = l;
      l = 1.0 - r;
      r = 1.0 - oldL;
    }
    faceRect.value = Rect.fromLTRB(l, t, r, b);
  }

  // -------------------------------------------------------------- features

  double _dist(FaceMeshPoint a, FaceMeshPoint b) =>
      sqrt(pow(a.x - b.x, 2) + pow(a.y - b.y, 2));

  double _ear(Map<int, FaceMeshPoint> p, List<int> i) {
    final dV1 = _dist(p[i[1]]!, p[i[5]]!);
    final dV2 = _dist(p[i[2]]!, p[i[4]]!);
    final dH = _dist(p[i[0]]!, p[i[3]]!);
    return dH == 0 ? 0.0 : (dV1 + dV2) / (2.0 * dH);
  }

  double _mar(Map<int, FaceMeshPoint> p, List<int> i) {
    final dV = _dist(p[i[2]]!, p[i[5]]!);
    final dH = _dist(p[i[0]]!, p[i[3]]!);
    return dH == 0 ? 0.0 : dV / dH;
  }

  // ----------------------------------------------------------- image convert

  InputImage? _toInputImage(CameraImage image) {
    final cam = _camera;
    final c = controller;
    if (cam == null || c == null || !Platform.isAndroid) return null;

    final comp = _orientations[c.value.deviceOrientation];
    if (comp == null) return null;
    final rot = cam.lensDirection == CameraLensDirection.front
        ? (cam.sensorOrientation + comp) % 360
        : (cam.sensorOrientation - comp + 360) % 360;

    final rotation = InputImageRotationValue.fromRawValue(rot);
    final format = InputImageFormatValue.fromRawValue(image.format.raw);
    if (rotation == null || format != InputImageFormat.nv21 || image.planes.length != 1) {
      return null;
    }

    // ML Kit reports coordinates in the upright image, so height swaps at 90/270
    _uprightHeight = (rot == 90 || rot == 270 ? image.width : image.height).toDouble();
    _uprightWidth = (rot == 90 || rot == 270 ? image.height : image.width).toDouble();
    _rotation = rot;

    final plane = image.planes.first;
    return InputImage.fromBytes(
      bytes: plane.bytes,
      metadata: InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: rotation,
        format: format!,
        bytesPerRow: plane.bytesPerRow,
      ),
    );
  }

  Future<void> dispose() async {
    try {
      await stop();
    } catch (_) {}
    await controller?.dispose();
    await _faceMesh.close();
    await _pose.close();
    _classifier.dispose();
    faceRect.dispose();
    await _out.close();
    await _perfOut.close();
  }
}

class _EyeSample {
  const _EyeSample(this.ms, this.closed);
  final int ms;
  final bool closed;
}

class _Det {
  const _Det(this.meshes, this.origin);
  final List<FaceMesh> meshes;
  final Offset origin; // top-left of the analysed image inside the full upright frame
}

class _Crop {
  const _Crop(this.input, this.origin);
  final InputImage input;
  final Offset origin;
}