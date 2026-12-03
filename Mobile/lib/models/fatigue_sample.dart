enum AlertTier { normal, mild, moderate, severe }

extension AlertTierX on AlertTier {
  String get label {
    switch (this) {
      case AlertTier.normal:
        return 'Normal';
      case AlertTier.mild:
        return 'Mild Fatigue';
      case AlertTier.moderate:
        return 'Moderate Fatigue';
      case AlertTier.severe:
        return 'Severe Fatigue';
    }
  }
}

class FatigueSample {
  final DateTime timestamp;
  final double faceScore; // 0-100, from EAR / PERCLOS / MAR
  final double poseScore; // 0-100, from head pitch / yaw
  final double postureScore; // 0-100, from shoulder slump
  final double msfi; // 0-100 fused (from the TFLite model)
  final AlertTier tier;

  // Raw readouts behind the three scores (shown in the breakdown).
  final double ear;
  final double mar;
  final double perclos; // 0-1, share of recent frames with eyes closed
  final double pitch; // degrees
  final double yaw; // degrees
  final double slump; // (shoulder y - nose y) / frame height

  FatigueSample({
    required this.timestamp,
    required this.faceScore,
    required this.poseScore,
    required this.postureScore,
    required this.msfi,
    required this.tier,
    this.ear = 0,
    this.mar = 0,
    this.perclos = 0,
    this.pitch = 0,
    this.yaw = 0,
    this.slump = 0,
  });

  static AlertTier tierFor(double msfi) {
    if (msfi >= 80) return AlertTier.severe;
    if (msfi >= 60) return AlertTier.moderate;
    if (msfi >= 40) return AlertTier.mild;
    return AlertTier.normal;
  }
}