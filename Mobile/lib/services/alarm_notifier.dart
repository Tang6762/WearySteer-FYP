import 'dart:isolate';
import 'dart:ui';

import 'package:flutter/foundation.dart';
import 'package:flutter_local_notifications/flutter_local_notifications.dart';

/// Action ids used by the alarm notification's buttons.
const kActionAwake = 'awake';
const kActionFalseAlarm = 'false_alarm';

/// Name under which the main isolate listens for button taps.
const _kPortName = 'wearysteer_alarm_actions';

/// Runs in a separate background isolate when a button is tapped, so it only
/// forwards the action id to the main isolate, where the alarm lives.
@pragma('vm:entry-point')
void alarmActionBackground(NotificationResponse response) {
  IsolateNameServer.lookupPortByName(_kPortName)?.send(response.actionId);
}

/// Shows the drowsiness alarm as a high-priority notification (heads-up, and
/// full-screen on a locked phone) while the app is out of focus. The siren and
/// vibration are produced elsewhere, so the notification itself is silent.
///
/// [onAction] receives [kActionAwake], [kActionFalseAlarm], or null when the
/// notification body itself was tapped (which also opens the app).
class AlarmNotifier {
  AlarmNotifier({required this.onAction});

  final void Function(String? actionId) onAction;

  final FlutterLocalNotificationsPlugin _plugin = FlutterLocalNotificationsPlugin();
  static const int _id = 1001;
  bool _ready = false;
  Future<void>? _initFuture;
  final ReceivePort _port = ReceivePort();

  Future<void> init() => _initFuture ??= _init();

  Future<void> _init() async {
    // Receive button taps forwarded by the background isolate.
    IsolateNameServer.removePortNameMapping(_kPortName);
    IsolateNameServer.registerPortWithName(_port.sendPort, _kPortName);
    _port.listen((id) => onAction(id as String?));

    try {
      await _plugin.initialize(
        const InitializationSettings(
          android: AndroidInitializationSettings('@mipmap/ic_launcher'),
        ),
        onDidReceiveNotificationResponse: (r) => onAction(r.actionId),
        onDidReceiveBackgroundNotificationResponse: alarmActionBackground,
      );
      final android = _plugin
          .resolvePlatformSpecificImplementation<AndroidFlutterLocalNotificationsPlugin>();
      await android?.requestNotificationsPermission();
      _ready = true;
    } catch (e) {
      debugPrint('WearySteer: notifications unavailable: $e');
    }
  }

  Future<void> showAlarm() async {
    await init();
    if (!_ready) return;
    try {
      await _plugin.show(
        _id,
        'DROWSINESS ALARM',
        'Severe drowsiness detected — pull over somewhere safe.',
        NotificationDetails(
          android: AndroidNotificationDetails(
            'wearysteer_alarm_v1',
            'Drowsiness alarm',
            channelDescription: 'Alerts you when severe drowsiness is detected.',
            importance: Importance.max,
            priority: Priority.max,
            category: AndroidNotificationCategory.alarm,
            fullScreenIntent: true,
            ongoing: true,
            autoCancel: false,
            playSound: false, // siren is played by AlarmPlayer / the native alarm
            enableVibration: false, // vibration is driven by the alarm itself
            visibility: NotificationVisibility.public,
            actions: <AndroidNotificationAction>[
              AndroidNotificationAction(kActionAwake, "I'M AWAKE",
                  showsUserInterface: false, cancelNotification: true),
              AndroidNotificationAction(kActionFalseAlarm, 'FALSE ALARM',
                  showsUserInterface: false, cancelNotification: true),
            ],
          ),
        ),
      );
    } catch (e) {
      debugPrint('WearySteer: could not show alarm notification: $e');
    }
  }

  Future<void> cancel() async {
    if (!_ready) return;
    try {
      await _plugin.cancel(_id);
    } catch (_) {}
  }
}