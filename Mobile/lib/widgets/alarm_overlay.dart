import 'package:flutter/material.dart';

/// Full-screen takeover shown while the audible alarm is sounding.
///
/// It only goes away when the driver taps the button, which is the point: the
/// alarm must be actively acknowledged, not merely outlasted.
class AlarmOverlay extends StatefulWidget {
  const AlarmOverlay({
    super.key,
    required this.violations,
    required this.onDismiss,
    required this.onFalseAlarm,
  });

  /// Alarms triggered so far this session.
  final int violations;

  /// Called when the driver acknowledges the alarm.
  final VoidCallback onDismiss;

  /// Called when the driver says this alarm was a false alarm.
  final VoidCallback onFalseAlarm;

  @override
  State<AlarmOverlay> createState() => _AlarmOverlayState();
}

class _AlarmOverlayState extends State<AlarmOverlay>
    with SingleTickerProviderStateMixin {
  late final AnimationController _pulse = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 700),
  )..repeat(reverse: true);

  @override
  void dispose() {
    _pulse.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Material(
      color: const Color(0xF50D1117),
      child: SafeArea(
        child: Center(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(28),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                FadeTransition(
                  opacity: Tween<double>(begin: 0.35, end: 1.0).animate(_pulse),
                  child: Container(
                    padding: const EdgeInsets.all(28),
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: const Color(0xFFE74C3C).withValues(alpha: 0.12),
                      border: Border.all(color: const Color(0xFFE74C3C), width: 2),
                      boxShadow: [
                        BoxShadow(
                          color: const Color(0xFFE74C3C).withValues(alpha: 0.45),
                          blurRadius: 36,
                          spreadRadius: 4,
                        ),
                      ],
                    ),
                    child: const Icon(
                      Icons.notifications_active_rounded,
                      size: 72,
                      color: Color(0xFFE74C3C),
                    ),
                  ),
                ),
                const SizedBox(height: 28),
                const Text(
                  'DROWSINESS ALARM',
                  textAlign: TextAlign.center,
                  style: TextStyle(
                    color: Color(0xFFE74C3C),
                    fontSize: 26,
                    fontWeight: FontWeight.w900,
                    letterSpacing: 1.4,
                  ),
                ),
                const SizedBox(height: 14),
                Text(
                  'Severe drowsiness detected.\n'
                      'Alarms this session: ${widget.violations}',
                  textAlign: TextAlign.center,
                  style: const TextStyle(
                    color: Colors.white70,
                    fontSize: 15,
                    height: 1.45,
                  ),
                ),
                const SizedBox(height: 8),
                const Text(
                  'Pull over somewhere safe as soon as you can.',
                  textAlign: TextAlign.center,
                  style: TextStyle(color: Colors.white38, fontSize: 13),
                ),
                const SizedBox(height: 32),
                SizedBox(
                  width: double.infinity,
                  child: FilledButton.icon(
                    onPressed: widget.onDismiss,
                    icon: const Icon(Icons.pan_tool_alt_rounded, size: 24),
                    label: const Text(
                      "I'M AWAKE — STOP ALARM",
                      style: TextStyle(fontSize: 16, fontWeight: FontWeight.w800),
                    ),
                    style: FilledButton.styleFrom(
                      backgroundColor: const Color(0xFFE74C3C),
                      foregroundColor: Colors.white,
                      padding: const EdgeInsets.symmetric(vertical: 20),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(14),
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 12),
                SizedBox(
                  width: double.infinity,
                  child: OutlinedButton.icon(
                    onPressed: widget.onFalseAlarm,
                    icon: const Icon(Icons.thumb_down_alt_outlined, size: 20),
                    label: const Text(
                      'FALSE ALARM',
                      style: TextStyle(fontSize: 15, fontWeight: FontWeight.w700),
                    ),
                    style: OutlinedButton.styleFrom(
                      foregroundColor: Colors.white70,
                      side: const BorderSide(color: Colors.white38),
                      padding: const EdgeInsets.symmetric(vertical: 16),
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(14),
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 12),
                const Text(
                  'The alarm keeps ringing until you press this button.',
                  textAlign: TextAlign.center,
                  style: TextStyle(color: Colors.white38, fontSize: 11),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}