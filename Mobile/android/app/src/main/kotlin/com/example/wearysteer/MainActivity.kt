package com.example.wearysteer

import android.content.Context
import android.media.AudioAttributes
import android.media.MediaPlayer
import android.media.RingtoneManager
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel

/**
 * Hosts the "wearysteer/alarm" channel. Fatigue alerts are rendered by the
 * native side so the app can buzz with a real vibration pattern and play the
 * device's alarm tone on the ALARM audio stream (which stays loud even when
 * the phone is on silent/vibrate).
 */
class MainActivity : FlutterActivity() {

    private var player: MediaPlayer? = null
    private var vibrator: Vibrator? = null

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL)
            .setMethodCallHandler { call, result ->
                try {
                    when (call.method) {
                        "vibrate" -> {
                            val raw = (call.arguments as? Map<*, *>)?.get("pattern") as? List<*>
                            val timings = raw?.mapNotNull { (it as? Number)?.toLong() } ?: emptyList()
                            vibrate(timings)
                            result.success(true)
                        }

                        "startAlarm" -> {
                            startAlarm()
                            result.success(true)
                        }

                        "stopAlarm" -> {
                            stopAlarm()
                            result.success(true)
                        }

                        else -> result.notImplemented()
                    }
                } catch (e: Exception) {
                    result.error("alarm_error", e.message ?: e.toString(), null)
                }
            }
    }

    // ------------------------------------------------------------------ haptics

    private fun vibratorService(): Vibrator? {
        if (vibrator == null) {
            vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                (getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager)
                    ?.defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
            }
        }
        return vibrator
    }

    /** [timings] uses the platform convention: off/on alternation in ms. */
    private fun vibrate(timings: List<Long>) {
        val v = vibratorService() ?: return
        if (!v.hasVibrator()) return
        val waveform = if (timings.isEmpty()) longArrayOf(0, 400) else timings.toLongArray()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            v.vibrate(VibrationEffect.createWaveform(waveform, -1))
        } else {
            @Suppress("DEPRECATION")
            v.vibrate(waveform, -1)
        }
    }

    // ------------------------------------------------------------------- alarm

    private fun startAlarm() {
        if (player?.isPlaying == true) return
        stopAlarm()

        val uri = RingtoneManager.getDefaultUri(RingtoneManager.TYPE_ALARM)
            ?: RingtoneManager.getDefaultUri(RingtoneManager.TYPE_RINGTONE)
            ?: RingtoneManager.getDefaultUri(RingtoneManager.TYPE_NOTIFICATION)
            ?: return

        val p = MediaPlayer()
        p.setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ALARM)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build()
        )
        p.setOnErrorListener { mp, _, _ ->
            runCatching { mp.release() }
            if (player === mp) player = null
            true
        }
        p.setDataSource(this, uri)
        p.isLooping = true
        p.prepare()
        p.setVolume(1f, 1f)
        p.start()
        player = p
    }

    private fun stopAlarm() {
        player?.let { p ->
            runCatching { if (p.isPlaying) p.stop() }
            runCatching { p.release() }
        }
        player = null
    }

    override fun onDestroy() {
        stopAlarm()
        super.onDestroy()
    }

    companion object {
        private const val CHANNEL = "wearysteer/alarm"
    }
}
