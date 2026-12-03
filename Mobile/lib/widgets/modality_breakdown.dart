import 'package:flutter/material.dart';
import '../models/fatigue_sample.dart';

class ModalityBreakdown extends StatelessWidget {
  const ModalityBreakdown({super.key, required this.sample});
  final FatigueSample sample;

  @override
  Widget build(BuildContext context) {
    final s = sample;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        _bar(
          'Facial dynamics (EAR / PERCLOS / MAR)',
          s.faceScore,
          const Color(0xFF3498DB),
          'EAR ${s.ear.toStringAsFixed(2)}  ·  PERCLOS ${(s.perclos * 100).toStringAsFixed(0)}%  ·  MAR ${s.mar.toStringAsFixed(2)}',
        ),
        const SizedBox(height: 10),
        _bar(
          'Head pose (pitch / yaw)',
          s.poseScore,
          const Color(0xFF9B59B6),
          'Pitch ${s.pitch.toStringAsFixed(0)}°  ·  Yaw ${s.yaw.toStringAsFixed(0)}°',
        ),
        const SizedBox(height: 10),
        _bar(
          'Posture proxy',
          s.postureScore,
          const Color(0xFF1ABC9C),
          'Shoulder–nose gap ${s.slump.toStringAsFixed(2)} of frame height',
        ),
      ],
    );
  }

  Widget _bar(String label, double value, Color color, String readout) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Expanded(child: Text(label, style: const TextStyle(color: Colors.white70, fontSize: 12))),
            Text('${value.toStringAsFixed(0)}%',
                style: const TextStyle(color: Colors.white, fontSize: 12, fontWeight: FontWeight.bold)),
          ],
        ),
        const SizedBox(height: 4),
        ClipRRect(
          borderRadius: BorderRadius.circular(6),
          child: LinearProgressIndicator(
            value: value.clamp(0, 100) / 100.0,
            minHeight: 8,
            backgroundColor: Colors.white12,
            valueColor: AlwaysStoppedAnimation<Color>(color),
          ),
        ),
        const SizedBox(height: 3),
        Text(readout, style: const TextStyle(color: Colors.white38, fontSize: 11)),
      ],
    );
  }
}