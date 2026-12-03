import 'dart:convert';
import 'dart:io';

import 'package:path_provider/path_provider.dart';

import '../models/fatigue_sample.dart';
import '../models/perf_stats.dart';

class _Row {
  _Row(this.tMs, this.perf, this.sample);
  final int tMs;
  final PerfStats perf;
  final FatigueSample? sample;
}

class _AlarmEvent {
  _AlarmEvent(this.tMs, this.msfi);
  final int tMs;
  final double msfi;
  bool falseAlarm = false;
}

/// Records one row per analysed frame while a test session is running, then
/// writes a JSON summary and a per-frame CSV when the session stops.
class TestSessionLogger {
  final List<_Row> _rows = [];
  final List<_AlarmEvent> _alarms = [];
  final Stopwatch _timer = Stopwatch();
  FatigueSample? _lastSample;
  DateTime _startedAt = DateTime.now();
  bool _recording = false;

  bool get isRecording => _recording;

  void startSession() {
    _rows.clear();
    _alarms.clear();
    _lastSample = null;
    _startedAt = DateTime.now();
    _timer
      ..reset()
      ..start();
    _recording = true;
  }

  void logSample(FatigueSample sample) {
    if (_recording) _lastSample = sample;
  }

  /// An alarm just sounded.
  void logAlarm(double msfi) {
    if (_recording) _alarms.add(_AlarmEvent(_timer.elapsedMilliseconds, msfi));
  }

  /// The driver marked the most recent alarm as a false alarm.
  void markLastAlarmFalse() {
    if (_recording && _alarms.isNotEmpty) _alarms.last.falseAlarm = true;
  }

  void logPerf(PerfStats stats) {
    if (!_recording) return;
    _rows.add(_Row(
      _timer.elapsedMilliseconds,
      stats,
      stats.faceDetected ? _lastSample : null,
    ));
  }

  Future<String> stopAndExportSession(String scenario, {String model = 'deep'}) async {
    _timer.stop();
    _recording = false;
    if (_rows.isEmpty) return 'No data recorded.';

    double mean(Iterable<double> v) =>
        v.isEmpty ? 0.0 : v.reduce((a, b) => a + b) / v.length;
    double r2(double v) => double.parse(v.toStringAsFixed(2));
    double p95(List<double> v) {
      if (v.isEmpty) return 0.0;
      final s = [...v]..sort();
      return s[((s.length - 1) * 0.95).round()];
    }

    final durationS = _timer.elapsedMilliseconds / 1000.0;
    final faceRows = _rows.where((r) => r.perf.faceDetected).toList();

    final stateFrames = <String, int>{for (final s in DriverState.values) s.name: 0};
    for (final r in _rows) {
      stateFrames[r.perf.state.name] = stateFrames[r.perf.state.name]! + 1;
    }

    final msfis = faceRows.map((r) => r.sample?.msfi).whereType<double>().toList();

    var alertFrames = 0;
    var alertEpisodes = 0;
    var prevAlert = false;
    for (final r in faceRows) {
      final inAlert = r.sample != null && r.sample!.tier != AlertTier.normal;
      if (inAlert) alertFrames++;
      if (inAlert && !prevAlert) alertEpisodes++;
      prevAlert = inAlert;
    }

    final summary = <String, Object?>{
      'scenario': scenario,
      'model': model,
      'started_at': _startedAt.toIso8601String(),
      'duration_seconds': r2(durationS),
      'frames_analyzed': _rows.length,
      'frames_with_face': faceRows.length,
      'frames_no_face': _rows.length - faceRows.length,
      'avg_fps': r2(_rows.length / durationS),
      'avg_cam_fps': r2(mean(_rows.where((r) => r.tMs > 1000).map((r) => r.perf.camFps))),
      'avg_model_ms': r2(mean(faceRows.map((r) => r.perf.modelMs))),
      'avg_pipeline_ms': r2(mean(faceRows.map((r) => r.perf.pipelineMs))),
      'p95_pipeline_ms': r2(p95(faceRows.map((r) => r.perf.pipelineMs).toList())),
      'state_frames': stateFrames,
      'peak_msfi': r2(msfis.isEmpty ? 0.0 : msfis.reduce((a, b) => a > b ? a : b)),
      'avg_msfi': r2(mean(msfis)),
      'alert_frames': alertFrames,
      'alert_episodes': alertEpisodes,
      'alarms': _alarms.length,
      'false_alarms': _alarms.where((a) => a.falseAlarm).length,
      'alarm_events': [
        for (final a in _alarms)
          {'t_ms': a.tMs, 'msfi': r2(a.msfi), 'false_alarm': a.falseAlarm},
      ],
    };

    // App-specific external folder: reachable from the PC with `adb pull`.
    final dir = await getExternalStorageDirectory() ?? await getApplicationDocumentsDirectory();
    final safe = scenario.replaceAll(RegExp(r'[^A-Za-z0-9_-]'), '_');
    final base = '${dir.path}/test_${safe}_${DateTime.now().millisecondsSinceEpoch}';

    await File('$base.json')
        .writeAsString(JsonEncoder.withIndent('  ').convert(summary));

    final csv = StringBuffer(
        't_ms,face,state,confidence,model_ms,pipeline_ms,fps,cam_fps,msfi,tier\n');
    for (final r in _rows) {
      final p = r.perf;
      csv.writeln([
        r.tMs,
        p.faceDetected ? 1 : 0,
        p.state.name,
        p.confidence.toStringAsFixed(1),
        p.modelMs.toStringAsFixed(3),
        p.pipelineMs.toStringAsFixed(1),
        p.fps.toStringAsFixed(1),
        p.camFps.toStringAsFixed(0),
        r.sample?.msfi.toStringAsFixed(1) ?? '',
        r.sample?.tier.name ?? '',
      ].join(','));
    }
    await File('$base.csv').writeAsString(csv.toString());

    return '$base (.json + .csv)';
  }
}