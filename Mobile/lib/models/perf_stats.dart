/// What the classifier currently thinks of the driver (or why it can't say).
enum DriverState { idle, noFace, noPose, alert, lowVigilance, drowsy }

extension DriverStateX on DriverState {
  String get label {
    switch (this) {
      case DriverState.idle:
        return 'Idle';
      case DriverState.noFace:
        return 'No face';
      case DriverState.noPose:
        return 'No pose';
      case DriverState.alert:
        return 'Alert';
      case DriverState.lowVigilance:
        return 'Low vigilance';
      case DriverState.drowsy:
        return 'Drowsy';
    }
  }
}

/// One snapshot of runtime performance + classifier output, emitted for every
/// analysed camera frame (including frames where no face was found).
class PerfStats {
  /// Time spent inside the TFLite interpreter only (ms).
  final double modelMs;

  /// Whole per-frame pipeline: ML Kit face mesh + pose + feature maths + model (ms).
  final double pipelineMs;

  /// Frames analysed per second (rolling 1 s window). Throttled by the service.
  final double fps;

  /// Frames delivered by the camera per second (rolling 1 s window).
  final double camFps;

  final bool faceDetected;
  final DriverState state;

  /// Smoothed probability (0-100) of [state], averaged over the last N frames.
  final double confidence;

  const PerfStats({
    required this.modelMs,
    required this.pipelineMs,
    required this.fps,
    required this.camFps,
    required this.faceDetected,
    required this.state,
    required this.confidence,
  });

  static const PerfStats idle = PerfStats(
    modelMs: 0,
    pipelineMs: 0,
    fps: 0,
    camFps: 0,
    faceDetected: false,
    state: DriverState.idle,
    confidence: 0,
  );
}