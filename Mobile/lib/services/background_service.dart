import 'package:flutter/foundation.dart';
import 'package:flutter_foreground_task/flutter_foreground_task.dart';

/// Entry point the Android foreground service calls when it starts. The real
/// work (camera + ML + alerts) stays in the normal app isolate; the service
/// exists so Android keeps the process, camera and CPU alive while the app is
/// in the background or the screen is off.
@pragma('vm:entry-point')
void backgroundStartCallback() {
  FlutterForegroundTask.setTaskHandler(_KeepAliveHandler());
}

class _KeepAliveHandler extends TaskHandler {
  @override
  Future<void> onStart(DateTime timestamp, TaskStarter starter) async {}

  @override
  void onRepeatEvent(DateTime timestamp) {}

  @override
  Future<void> onDestroy(DateTime timestamp, bool isTimeout) async {}
}

/// Starts/stops the "monitoring" foreground service (camera type) so
/// detection keeps running when the app is not in focus.
class BackgroundService {
  static bool _initialised = false;

  /// Call once from main(), after FlutterForegroundTask.initCommunicationPort().
  static void init() {
    if (_initialised) return;
    _initialised = true;
    FlutterForegroundTask.init(
      androidNotificationOptions: AndroidNotificationOptions(
        channelId: 'wearysteer_monitoring',
        channelName: 'Drowsiness monitoring',
        channelDescription: 'Shown while WearySteer monitors you in the background.',
        onlyAlertOnce: true,
      ),
      iosNotificationOptions: const IOSNotificationOptions(
        showNotification: false,
        playSound: false,
      ),
      foregroundTaskOptions: ForegroundTaskOptions(
        eventAction: ForegroundTaskEventAction.nothing(),
        allowWakeLock: true,
      ),
    );
  }

  /// Must be called while the app is visible (e.g. from the Start button):
  /// Android only lets a camera foreground service start from the foreground.
  static Future<void> start() async {
    try {
      final perm = await FlutterForegroundTask.checkNotificationPermission();
      if (perm != NotificationPermission.granted) {
        await FlutterForegroundTask.requestNotificationPermission();
      }
      if (await FlutterForegroundTask.isRunningService) return;
      await FlutterForegroundTask.startService(
        serviceId: 256,
        serviceTypes: [ForegroundServiceTypes.camera],
        notificationTitle: 'WearySteer is monitoring',
        notificationText: 'Drowsiness detection is running',
        callback: backgroundStartCallback,
      );
    } catch (e) {
      // Never block monitoring because the background service failed.
      debugPrint('WearySteer: background service failed to start: $e');
    }
  }

  static Future<void> stop() async {
    try {
      if (await FlutterForegroundTask.isRunningService) {
        await FlutterForegroundTask.stopService();
      }
    } catch (e) {
      debugPrint('WearySteer: background service failed to stop: $e');
    }
  }
}