import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:vibration/vibration.dart';

/// Destination for the physical feedback the alert system produces.
///
/// Kept behind an interface so the counting rules in `AlertController` can be
/// unit-tested without touching the platform.
abstract class AlertOutput {
  /// Buzz with [pattern], using the platform's off/on millisecond convention.
  Future<void> vibrate(List<int> pattern);

  /// Start the audible alarm; it keeps sounding until [stopAlarm].
  Future<void> startAlarm();

  /// Silence the audible alarm.
  Future<void> stopAlarm();
}

/// Vibration goes through the `vibration` plugin (the same one AlarmPlayer
/// already uses and which works), because the custom `wearysteer/alarm`
/// channel was silently failing / missing and only fell back to a barely
/// perceptible haptic tick. The channel is kept as a secondary route, then
/// HapticFeedback as a last resort.
///
/// The alarm itself still uses the native channel (see `MainActivity.kt`),
/// degrading to a system alert sound where it is unavailable.
class PlatformAlertOutput implements AlertOutput {
  static const MethodChannel _channel = MethodChannel('wearysteer/alarm');

  bool _fallbackAlarm = false;

  @override
  Future<void> vibrate(List<int> pattern) async {
    // 1) vibration plugin (needs android.permission.VIBRATE in the manifest)
    try {
      await Vibration.vibrate(pattern: pattern);
      return;
    } catch (e) {
      debugPrint('WearySteer: vibration plugin failed: $e');
    }
    // 2) native channel
    try {
      await _channel.invokeMethod<void>('vibrate', {'pattern': pattern});
      return;
    } on MissingPluginException {
      // fall through
    } on PlatformException catch (e) {
      debugPrint('WearySteer: vibration failed: ${e.message}');
    }
    // 3) last resort
    await _hapticFallback();
  }

  @override
  Future<void> startAlarm() async {
    // Vibrate continuously for as long as the alarm sounds.
    try {
      await Vibration.vibrate(pattern: [0, 600, 400], repeat: 0);
    } catch (e) {
      debugPrint('WearySteer: alarm vibration failed: $e');
    }
    try {
      await _channel.invokeMethod<void>('startAlarm');
    } on MissingPluginException {
      // No native alarm available: at least make one sound.
      if (_fallbackAlarm) return;
      _fallbackAlarm = true;
      await SystemSound.play(SystemSoundType.alert);
    } on PlatformException catch (e) {
      debugPrint('WearySteer: alarm failed: ${e.message}');
    }
  }

  @override
  Future<void> stopAlarm() async {
    _fallbackAlarm = false;
    try {
      await Vibration.cancel();
    } catch (_) {}
    try {
      await _channel.invokeMethod<void>('stopAlarm');
    } on MissingPluginException {
      // Nothing to silence where there is no native alarm.
    } on PlatformException catch (e) {
      debugPrint('WearySteer: stopping alarm failed: ${e.message}');
    }
  }

  Future<void> _hapticFallback() async {
    try {
      await HapticFeedback.vibrate();
    } catch (_) {
      // Some platforms have no haptics at all; ignore.
    }
  }
}