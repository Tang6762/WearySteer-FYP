import 'dart:async';

import 'package:flutter/foundation.dart';

import '../models/fatigue_sample.dart';
import 'alert_output.dart';

/// Alert policy: the moment a frame is classified [AlertTier.severe], the
/// audible alarm starts (with continuous vibration, see [AlertOutput]). There
/// are no preliminary vibration-only warnings and no dwell time.
///
/// The alarm keeps sounding until [dismissAlarm] ("I'm awake" button). After a
/// dismissal, [alarmRearm] must pass before a severe frame can sound it again.
///
/// State is scoped to one session: Start begins at zero, pausing or resetting
/// silences anything still playing.
class AlertController extends ChangeNotifier {
  AlertController({
    AlertOutput? output,
    this.alarmRearm = const Duration(seconds: 3),
    this.falseAlarmRearm = const Duration(seconds: 15),
  }) : _output = output ?? PlatformAlertOutput();

  final AlertOutput _output;

  /// After "I'm awake", how long before a severe frame may re-trigger the alarm.
  final Duration alarmRearm;

  /// Longer quiet period after the driver marks an alarm as false.
  final Duration falseAlarmRearm;

  int _alarms = 0;
  int _falseAlarms = 0;
  bool _lastWasFalse = false;
  bool _alarmActive = false;
  bool _sessionActive = false;
  DateTime? _dismissedAt;

  /// Number of alarms triggered in the current session.
  int get violations => _alarms;

  /// Alarms the driver marked as false in the current session.
  int get falseAlarms => _falseAlarms;

  /// True while the audible alarm is sounding.
  bool get alarmActive => _alarmActive;

  /// Whether a session (Start pressed) is running.
  bool get sessionActive => _sessionActive;

  /// Starts a fresh session: counter back to zero, any alarm silenced.
  void startSession() {
    _sessionActive = true;
    resetSession();
  }

  /// Ends the session without clearing the recorded count.
  Future<void> stopSession() async {
    _sessionActive = false;
    if (!_alarmActive) return;
    _alarmActive = false;
    notifyListeners();
    await _output.stopAlarm();
  }

  /// Clears the counter and silences anything currently playing.
  void resetSession() {
    if (_alarmActive) unawaited(_output.stopAlarm());
    _alarmActive = false;
    _alarms = 0;
    _falseAlarms = 0;
    _lastWasFalse = false;
    _dismissedAt = null;
    notifyListeners();
  }

  /// Feeds one classified frame. [now] is injectable for tests.
  void update(AlertTier tier, DateTime now) {
    if (!_sessionActive || _alarmActive || tier != AlertTier.severe) return;
    final d = _dismissedAt;
    if (d != null && now.difference(d) < (_lastWasFalse ? falseAlarmRearm : alarmRearm)) return;

    _alarms++;
    _alarmActive = true;
    unawaited(_output.startAlarm());
    notifyListeners();
  }

  /// Silences the alarm; called by "I'm awake" ([falseAlarm] false) or
  /// "False alarm" ([falseAlarm] true).
  Future<void> dismissAlarm({bool falseAlarm = false, DateTime? now}) async {
    if (!_alarmActive) return;
    _alarmActive = false;
    _lastWasFalse = falseAlarm;
    if (falseAlarm) _falseAlarms++;
    _dismissedAt = now ?? DateTime.now();
    notifyListeners();
    await _output.stopAlarm();
  }

  @override
  void dispose() {
    if (_alarmActive) unawaited(_output.stopAlarm());
    _alarmActive = false;
    super.dispose();
  }
}