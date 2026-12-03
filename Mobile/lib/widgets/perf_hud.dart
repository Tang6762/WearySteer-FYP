import 'dart:ui' show FontFeature;

import 'package:flutter/material.dart';

import '../models/perf_stats.dart';

/// Translucent heads-up display drawn over the camera preview:
/// driver state + confidence, FPS, and latency.
class PerfHud extends StatelessWidget {
  const PerfHud({super.key, required this.stats});
  final PerfStats stats;

  static Color _stateColor(DriverState s) {
    switch (s) {
      case DriverState.alert:
        return const Color(0xFF2ECC71);
      case DriverState.lowVigilance:
        return const Color(0xFFF1C40F);
      case DriverState.drowsy:
        return const Color(0xFFE74C3C);
      case DriverState.idle:
      case DriverState.noFace:
      case DriverState.noPose:
        return Colors.white54;
    }
  }

  @override
  Widget build(BuildContext context) {
    final color = _stateColor(stats.state);
    const mono = TextStyle(
      color: Colors.white70,
      fontSize: 11,
      fontFeatures: [FontFeature.tabularFigures()],
    );

    final fpsLine =
        'FPS ${stats.fps.toStringAsFixed(1)}  ·  Cam ${stats.camFps.toStringAsFixed(0)}';
    final modelPart =
    stats.faceDetected ? '${stats.modelMs.toStringAsFixed(2)} ms' : '—';
    final latencyLine =
        'Model $modelPart  ·  Total ${stats.pipelineMs.toStringAsFixed(0)} ms';

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(0.55),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: color.withOpacity(0.6)),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Container(
                width: 8,
                height: 8,
                decoration: BoxDecoration(color: color, shape: BoxShape.circle),
              ),
              const SizedBox(width: 8),
              Text(
                stats.state.label,
                style: TextStyle(color: color, fontWeight: FontWeight.bold, fontSize: 14),
              ),
              if (stats.faceDetected) ...[
                const SizedBox(width: 8),
                Text(
                  '${stats.confidence.toStringAsFixed(0)}%',
                  style: const TextStyle(
                      color: Colors.white, fontWeight: FontWeight.bold, fontSize: 14),
                ),
              ],
            ],
          ),
          const SizedBox(height: 4),
          Text(fpsLine, style: mono),
          Text(latencyLine, style: mono),
        ],
      ),
    );
  }
}