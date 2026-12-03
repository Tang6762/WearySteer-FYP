import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart' show ValueListenable;
import 'package:flutter/material.dart';
import 'package:flutter/scheduler.dart';

/// Camera preview that digitally pans/zooms to keep the driver's face centred.
///
/// [faceRect] is the face box in 0-1 preview coordinates (already mirrored for
/// the front camera by LiveCameraService). While no face has been seen for
/// ~1.2 s, or when [enabled] is false, the view eases back to the full frame.
class FaceFollowPreview extends StatefulWidget {
  const FaceFollowPreview({
    super.key,
    required this.controller,
    required this.faceRect,
    this.enabled = true,
  });

  final CameraController controller;
  final ValueListenable<Rect?> faceRect;
  final bool enabled;

  @override
  State<FaceFollowPreview> createState() => _FaceFollowPreviewState();
}

class _View {
  const _View(this.cx, this.cy, this.scale);
  final double cx; // window centre, 0-1
  final double cy;
  final double scale; // 1 = full frame
}

class _FaceFollowPreviewState extends State<FaceFollowPreview>
    with SingleTickerProviderStateMixin {
  static const _maxZoom = 2.0; // never zoom in further than 2x
  static const _faceFill = 0.5; // face height as a fraction of the visible height
  static const _loseAfter = Duration(milliseconds: 1200);
  static const _ease = 0.12; // per-frame smoothing (higher = snappier)
  static const _full = _View(0.5, 0.5, 1.0);

  late final Ticker _ticker;
  final ValueNotifier<_View> _view = ValueNotifier<_View>(_full);
  _View _target = _full;
  Duration _now = Duration.zero;
  Duration _lastSeen = Duration.zero;

  @override
  void initState() {
    super.initState();
    widget.faceRect.addListener(_onRect);
    _ticker = createTicker(_onTick)..start();
  }

  void _onRect() {
    final r = widget.faceRect.value;
    if (r == null || r.height <= 0.01) return; // timeout in _onTick handles loss
    final s = (_faceFill / r.height).clamp(1.0, _maxZoom).toDouble();
    final half = 0.5 / s; // keep the zoom window inside the frame
    _target = _View(
      r.center.dx.clamp(half, 1 - half).toDouble(),
      r.center.dy.clamp(half, 1 - half).toDouble(),
      s,
    );
    _lastSeen = _now;
  }

  void _onTick(Duration elapsed) {
    _now = elapsed;
    final t = (!widget.enabled || _now - _lastSeen > _loseAfter) ? _full : _target;
    final v = _view.value;
    final nx = v.cx + (t.cx - v.cx) * _ease;
    final ny = v.cy + (t.cy - v.cy) * _ease;
    final ns = v.scale + (t.scale - v.scale) * _ease;
    if ((nx - v.cx).abs() < 0.0005 &&
        (ny - v.cy).abs() < 0.0005 &&
        (ns - v.scale).abs() < 0.0005) {
      return;
    }
    _view.value = _View(nx, ny, ns);
  }

  @override
  void dispose() {
    widget.faceRect.removeListener(_onRect);
    _ticker.dispose();
    _view.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final c = widget.controller;
    final sensorAr = c.value.aspectRatio; // landscape width / height
    final portrait = MediaQuery.of(context).orientation == Orientation.portrait;
    final displayAr = portrait ? 1 / sensorAr : sensorAr;
    const h = 1000.0;
    final w = h * displayAr;

    return ClipRect(
      child: SizedBox.expand(
        child: FittedBox(
          fit: BoxFit.cover, // fill the area instead of stretching
          clipBehavior: Clip.hardEdge,
          child: SizedBox(
            width: w,
            height: h,
            child: ValueListenableBuilder<_View>(
              valueListenable: _view,
              child: CameraPreview(c), // built once, only the transform animates
              builder: (context, v, child) {
                final m = Matrix4.translationValues(w / 2, h / 2, 0) *
                    Matrix4.diagonal3Values(v.scale, v.scale, 1) *
                    Matrix4.translationValues(-v.cx * w, -v.cy * h, 0);
                return Transform(transform: m, child: child);
              },
            ),
          ),
        ),
      ),
    );
  }
}