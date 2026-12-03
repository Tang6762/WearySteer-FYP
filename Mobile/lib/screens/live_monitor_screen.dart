import 'dart:async';

import 'package:flutter/material.dart';
import '../models/fatigue_sample.dart';
import '../models/perf_stats.dart';
import '../services/alarm_notifier.dart';
import '../services/alarm_player.dart';
import '../services/background_service.dart';
import '../services/alert_controller.dart';
import '../services/live_camera_service.dart';
import '../services/test_session_logger.dart';
import '../widgets/alarm_overlay.dart';
import '../widgets/alert_banner.dart';
import '../widgets/face_follow_preview.dart';
import '../widgets/modality_breakdown.dart';
import '../widgets/msfi_gauge.dart';
import '../widgets/perf_hud.dart';
import 'dashboard_screen.dart';

class LiveMonitorScreen extends StatefulWidget {
  const LiveMonitorScreen({super.key});

  @override
  State<LiveMonitorScreen> createState() => _LiveMonitorScreenState();
}

class _LiveMonitorScreenState extends State<LiveMonitorScreen> with WidgetsBindingObserver {
  final LiveCameraService _camera = LiveCameraService();
  final AlertController _alerts = AlertController();

  // Audible + haptic alarm, driven by AlertController.alarmActive.
  // If AlertController already plays its own sound, set this to false to avoid doubling up.
  static const _screenAlarm = false;
  final AlarmPlayer _alarm = AlarmPlayer();
  // Notification shown instead of the overlay while the app is out of focus.
  late final AlarmNotifier _notifier = AlarmNotifier(onAction: _onNotificationAction);
  AppLifecycleState _lifecycle = AppLifecycleState.resumed;
  bool _prevAlarmActive = false;
  bool _followFace = true; // digital pan/zoom onto the driver's face

  final List<FatigueSample> _history = [];

  // Test-session logging: one export per Start -> Pause run.
  final TestSessionLogger _testLogger = TestSessionLogger();
  static const _scenario = 'session'; // label used in the exported test file names

  // HUD values live in a ValueNotifier so a perf update only rebuilds the
  // small HUD widget, not the whole screen (keeps the preview smooth).
  final ValueNotifier<PerfStats> _perf = ValueNotifier<PerfStats>(PerfStats.idle);
  StreamSubscription<PerfStats>? _perfSub;

  FatigueSample _current = FatigueSample(
    timestamp: DateTime.now(),
    faceScore: 0,
    poseScore: 0,
    postureScore: 0,
    msfi: 0,
    tier: AlertTier.normal,
  );
  bool _running = false;
  bool _cameraReady = false;
  String? _cameraError;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _notifier.init();
    _alerts.addListener(_onAlertsChanged);
    _camera.stream.listen((sample) {
      _testLogger.logSample(sample);
      final wasAlarming = _alerts.alarmActive;
      _alerts.update(sample.tier, sample.timestamp);
      if (!wasAlarming && _alerts.alarmActive) _testLogger.logAlarm(sample.msfi);
      if (!mounted) return;
      setState(() {
        _current = sample;
        _history.add(sample);
        if (_history.length > 200) _history.removeAt(0);
      });
    });
    _perfSub = _camera.perfStream.listen((p) {
      _testLogger.logPerf(p);
      // ignore a late in-flight frame that finishes after Pause was pressed
      if (mounted && _running) _perf.value = p;
    });
    _initCamera();
  }

  void _onAlertsChanged() {
    final active = _alerts.alarmActive;
    if (_screenAlarm) _alarm.setActive(active);
    final outOfFocus =
        _lifecycle == AppLifecycleState.paused || _lifecycle == AppLifecycleState.hidden;
    if (active && !_prevAlarmActive && outOfFocus) {
      _notifier.showAlarm();
    } else if (!active && _prevAlarmActive) {
      _notifier.cancel();
    }
    _prevAlarmActive = active;
    if (mounted) setState(() {});
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    _lifecycle = state;
    if (state == AppLifecycleState.resumed) {
      _notifier.cancel(); // the in-app overlay takes over
    } else if ((state == AppLifecycleState.paused || state == AppLifecycleState.hidden) &&
        _alerts.alarmActive) {
      _notifier.showAlarm(); // alarm already ringing when the app lost focus
    }
  }

  /// Silences the alarm. [falseAlarm] also records it as a false alarm.
  void _dismissAlarm({bool falseAlarm = false}) {
    if (!_alerts.alarmActive) return; // already silenced (e.g. stale notification tap)
    if (falseAlarm) _testLogger.markLastAlarmFalse();
    _alarm.setActive(false);
    _alerts.dismissAlarm(falseAlarm: falseAlarm);
    _notifier.cancel();
  }

  void _onNotificationAction(String? id) {
    if (id == kActionAwake) {
      _dismissAlarm();
    } else if (id == kActionFalseAlarm) {
      _dismissAlarm(falseAlarm: true);
    }
  }

  Future<void> _initCamera() async {
    try {
      await _camera.initialize();
      if (!mounted) return;
      setState(() => _cameraReady = true);
    } catch (e) {
      if (!mounted) return;
      setState(() => _cameraError =
      'Camera unavailable: $e\n\nGrant camera permission in device Settings and restart the app.');
    }
  }

  Future<void> _toggleRunning() async {
    if (!_cameraReady) return;
    setState(() => _running = !_running);
    if (_running) {
      _camera.reset(); // clear the smoothing buffer so old frames don't leak in
      _alerts.startSession(); // fresh violation budget for this run
      _testLogger.startSession();
      await BackgroundService.start(); // keeps camera + detection alive in background
      await _camera.start();
    } else {
      await _camera.stop();
      await BackgroundService.stop();
      await _alerts.stopSession(); // don't leave an alarm ringing behind us
      await _alarm.setActive(false);
      await _notifier.cancel();
      _perf.value = PerfStats.idle;
      await _testLogger.stopAndExportSession(_scenario);
    }
  }

  void _reset() {
    _camera.reset();
    _alerts.resetSession();
    _alarm.setActive(false);
    setState(() => _history.clear());
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _notifier.cancel();
    BackgroundService.stop();
    _perfSub?.cancel();
    _alarm.dispose();
    _alerts.dispose();
    _perf.dispose();
    _camera.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Stack(
      children: [
        Scaffold(
          backgroundColor: const Color(0xFF0D1117),
          appBar: AppBar(
            backgroundColor: const Color(0xFF0D1117),
            elevation: 0,
            titleSpacing: 16,
            title: _buildBrandTitle(),
            actions: [
              IconButton(
                icon: Icon(_followFace ? Icons.center_focus_strong : Icons.center_focus_weak),
                tooltip: _followFace ? 'Face follow: on' : 'Face follow: off',
                onPressed: () => setState(() => _followFace = !_followFace),
              ),
              IconButton(
                icon: const Icon(Icons.show_chart),
                tooltip: 'Trend dashboard',
                onPressed: () => Navigator.of(context).push(
                  MaterialPageRoute(builder: (_) => DashboardScreen(history: _history)),
                ),
              ),
            ],
          ),
          body: Column(
            children: [
              Expanded(
                flex: 4,
                child: Stack(
                  fit: StackFit.expand,
                  children: [
                    _buildCameraArea(),
                    Positioned(top: 12, left: 12, right: 12, child: AlertBanner(tier: _current.tier)),
                    Positioned(
                      left: 12,
                      bottom: 12,
                      child: ValueListenableBuilder<PerfStats>(
                        valueListenable: _perf,
                        builder: (context, stats, _) => PerfHud(stats: stats),
                      ),
                    ),
                  ],
                ),
              ),
              Expanded(
                flex: 6,
                child: Container(
                  width: double.infinity,
                  padding: const EdgeInsets.all(20),
                  decoration: const BoxDecoration(
                    color: Color(0xFF161B22),
                    borderRadius: BorderRadius.only(topLeft: Radius.circular(24), topRight: Radius.circular(24)),
                  ),
                  child: SingleChildScrollView(
                    child: Column(
                      children: [
                        MsfiGauge(msfi: _current.msfi, tier: _current.tier),
                        const SizedBox(height: 4),
                        Text(
                          _current.tier.label,
                          style: TextStyle(color: tierColor(_current.tier), fontWeight: FontWeight.bold, fontSize: 16),
                        ),
                        const SizedBox(height: 6),
                        _ViolationStatus(
                          violations: _alerts.violations,
                          falseAlarms: _alerts.falseAlarms,
                          alarmActive: _alerts.alarmActive,
                        ),
                        const SizedBox(height: 4),
                        const Text(
                          'Live MSFI from on-device TFLite model (EAR / MAR / shoulder slump).',
                          textAlign: TextAlign.center,
                          style: TextStyle(color: Colors.white38, fontSize: 11),
                        ),
                        const SizedBox(height: 16),
                        const Align(
                          alignment: Alignment.centerLeft,
                          child: Text('Per-modality breakdown',
                              style: TextStyle(color: Colors.white, fontWeight: FontWeight.bold)),
                        ),
                        const SizedBox(height: 12),
                        ModalityBreakdown(sample: _current),
                        const SizedBox(height: 24),
                        Row(
                          children: [
                            Expanded(
                              child: ElevatedButton.icon(
                                onPressed: _toggleRunning,
                                icon: Icon(_running ? Icons.pause : Icons.play_arrow),
                                label: Text(_running ? 'Pause' : 'Start'),
                                style: ElevatedButton.styleFrom(
                                  backgroundColor: _running ? Colors.orange : Colors.green,
                                  foregroundColor: Colors.white,
                                  padding: const EdgeInsets.symmetric(vertical: 14),
                                ),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 10),
                        SizedBox(
                          width: double.infinity,
                          child: OutlinedButton.icon(
                            onPressed: _reset,
                            icon: const Icon(Icons.refresh),
                            label: const Text('Reset session'),
                            style: OutlinedButton.styleFrom(
                              foregroundColor: Colors.white70,
                              padding: const EdgeInsets.symmetric(vertical: 14),
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
        // Keeps ringing, over everything, until the driver acknowledges it.
        if (_alerts.alarmActive)
          Positioned.fill(
            child: AlarmOverlay(
              violations: _alerts.violations,
              onDismiss: _dismissAlarm,
              onFalseAlarm: () => _dismissAlarm(falseAlarm: true),
            ),
          ),
      ],
    );
  }

  /// Styled "WearySteer" brand title: a small glowing steering-wheel icon
  /// next to a gold-gradient wordmark with tightened, weighted letterforms.
  Widget _buildBrandTitle() {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          padding: const EdgeInsets.all(6),
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            gradient: const LinearGradient(
              colors: [Color(0xFFF39C12), Color(0xFFE67E22)],
              begin: Alignment.topLeft,
              end: Alignment.bottomRight,
            ),
            boxShadow: [
              BoxShadow(
                color: const Color(0xFFF39C12).withOpacity(0.45),
                blurRadius: 10,
                spreadRadius: 1,
              ),
            ],
          ),
          child: const Icon(Icons.remove_red_eye_rounded, size: 16, color: Color(0xFF0D1117)),
        ),
        const SizedBox(width: 10),
        ShaderMask(
          shaderCallback: (bounds) => const LinearGradient(
            colors: [Color(0xFFFFE0A3), Color(0xFFF39C12)],
            begin: Alignment.topLeft,
            end: Alignment.bottomRight,
          ).createShader(bounds),
          child: const Text(
            'WearySteer',
            style: TextStyle(
              color: Colors.white,
              fontSize: 22,
              fontWeight: FontWeight.w800,
              letterSpacing: 0.6,
              height: 1.0,
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildCameraArea() {
    if (_cameraError != null) {
      return Container(
        color: const Color(0xFF161B22),
        padding: const EdgeInsets.all(24),
        child: Center(
          child: Text(_cameraError!, textAlign: TextAlign.center, style: const TextStyle(color: Colors.white70)),
        ),
      );
    }
    if (!_cameraReady || _camera.controller == null) {
      return const Center(child: CircularProgressIndicator());
    }
    return FaceFollowPreview(
      controller: _camera.controller!,
      faceRect: _camera.faceRect,
      enabled: _followFace,
    );
  }
}

/// Compact "alarms this session" indicator under the gauge.
class _ViolationStatus extends StatelessWidget {
  const _ViolationStatus({
    required this.violations,
    required this.falseAlarms,
    required this.alarmActive,
  });

  final int violations;
  final int falseAlarms;
  final bool alarmActive;

  @override
  Widget build(BuildContext context) {
    final color = alarmActive ? const Color(0xFFE74C3C) : Colors.white54;
    final text = alarmActive
        ? 'Alarm active — press the button to silence'
        : 'Alarms: $violations · False alarms: $falseAlarms';

    return Row(
      mainAxisSize: MainAxisSize.min,
      mainAxisAlignment: MainAxisAlignment.center,
      children: [
        Icon(alarmActive ? Icons.notifications_active : Icons.notifications_none, size: 14, color: color),
        const SizedBox(width: 6),
        Flexible(
          child: Text(
            text,
            textAlign: TextAlign.center,
            style: TextStyle(color: color, fontSize: 12, fontWeight: FontWeight.w600),
          ),
        ),
      ],
    );
  }
}