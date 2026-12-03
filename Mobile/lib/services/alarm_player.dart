import 'dart:math';
import 'dart:typed_data';

import 'package:audioplayers/audioplayers.dart';
import 'package:vibration/vibration.dart';

/// Loud looping two-tone siren + repeating vibration while the alarm is active.
///
/// No audio asset needed: the siren is synthesised as a WAV in memory.
/// Plays on the ALARM audio stream, so it follows the phone's alarm volume.
class AlarmPlayer {
  final AudioPlayer _player = AudioPlayer();
  late final Uint8List _siren = _buildSiren();
  bool _active = false;
  bool _disposed = false;

  bool get isActive => _active;

  /// Idempotent: safe to call on every AlertController change.
  Future<void> setActive(bool on) async {
    if (_disposed || on == _active) return;
    _active = on;
    try {
      if (on) {
        await _start();
      } else {
        await _stop();
      }
    } catch (_) {
      // Never let an audio/vibration failure crash the monitoring loop.
    }
  }

  Future<void> _start() async {
    try {
      await _player.setAudioContext(AudioContext(
        android: const AudioContextAndroid(
          usageType: AndroidUsageType.alarm,
          contentType: AndroidContentType.sonification,
          audioFocus: AndroidAudioFocus.gain,
        ),
      ));
    } catch (_) {}
    await _player.setReleaseMode(ReleaseMode.loop);
    await _player.setVolume(1.0);
    await _player.play(BytesSource(_siren));

    if ((await Vibration.hasVibrator()) == true) {
      // wait 0ms, buzz 600ms, pause 400ms ... repeat from index 0 until cancelled
      Vibration.vibrate(pattern: [0, 600, 400], repeat: 0);
    }
  }

  Future<void> _stop() async {
    await _player.stop();
    await Vibration.cancel();
  }

  Future<void> dispose() async {
    _disposed = true;
    _active = false;
    try {
      await _player.stop();
      await _player.dispose();
      await Vibration.cancel();
    } catch (_) {}
  }

  /// 1.2 s, 22.05 kHz, 16-bit mono WAV alternating 900 Hz / 1400 Hz every 0.3 s.
  static Uint8List _buildSiren() {
    const rate = 22050;
    const seconds = 1.2;
    final n = (rate * seconds).toInt();
    final data = ByteData(44 + n * 2);

    void tag(int offset, String s) {
      for (var i = 0; i < s.length; i++) {
        data.setUint8(offset + i, s.codeUnitAt(i));
      }
    }

    tag(0, 'RIFF');
    data.setUint32(4, 36 + n * 2, Endian.little);
    tag(8, 'WAVE');
    tag(12, 'fmt ');
    data.setUint32(16, 16, Endian.little); // fmt chunk size
    data.setUint16(20, 1, Endian.little); // PCM
    data.setUint16(22, 1, Endian.little); // mono
    data.setUint32(24, rate, Endian.little);
    data.setUint32(28, rate * 2, Endian.little); // byte rate
    data.setUint16(32, 2, Endian.little); // block align
    data.setUint16(34, 16, Endian.little); // bits per sample
    tag(36, 'data');
    data.setUint32(40, n * 2, Endian.little);

    var phase = 0.0;
    for (var i = 0; i < n; i++) {
      final t = i / rate;
      final f = (t % 0.6) < 0.3 ? 900.0 : 1400.0;
      phase += 2 * pi * f / rate;
      data.setInt16(44 + i * 2, (sin(phase) * 0.9 * 32767).round(), Endian.little);
    }
    return data.buffer.asUint8List();
  }
}