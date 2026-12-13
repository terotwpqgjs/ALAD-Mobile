package com.alad.app.core.audio

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Makes quiet / distant / muffled speech easier for the model to recognise.
 *
 * Works on 16 kHz, 16-bit, mono, little-endian PCM (what AudioCaptureManager produces).
 * It costs well under 1 ms per 40 ms chunk, so it adds no noticeable delay.
 *
 * Steps for every chunk:
 *  1. High-pass filter (~120 Hz): removes rumble / DC offset that wastes headroom.
 *  2. Noise-floor tracking: learns how loud the background is.
 *  3. Automatic gain control: raises quiet speech up to a target level (max ~+28 dB),
 *     lowers it quickly if it gets too loud. Background noise alone is NOT boosted much.
 *  4. Soft limiter: prevents harsh clipping after the boost.
 *
 * Not thread-safe: use one instance per capture session, from the capture thread only.
 */
class AudioEnhancer(sampleRate: Int = 16000) {

    companion object {
        private const val TARGET_RMS = 3500f      // where speech should sit (~ -20 dBFS)
        private const val MAX_GAIN = 25f          // ~ +28 dB, for very distant / faint speech
        private const val IDLE_GAIN = 4f          // gain kept ready during pauses (first word isn't lost)
        private const val MIN_SPEECH_RMS = 60f    // below this it is treated as silence/noise
        private const val ATTACK = 0.5f           // gain going DOWN (loud): fast, per chunk
        private const val RELEASE = 0.15f         // gain going UP (quiet speech): ~250 ms
        private const val IDLE_RELEASE = 0.02f    // gain drifting back to idle during silence
        private const val LIMITER_KNEE = 24000f
    }

    // High-pass biquad (fc = 120 Hz, Q = 0.707), direct form I
    private val b0: Float
    private val b1: Float
    private val b2: Float
    private val a1: Float
    private val a2: Float
    private var x1 = 0f
    private var x2 = 0f
    private var y1 = 0f
    private var y2 = 0f

    private var gain = IDLE_GAIN
    private var noiseFloor = 50f

    init {
        val w0 = 2.0 * PI * 120.0 / sampleRate
        val alpha = sin(w0) / (2.0 * 0.7071)
        val c = cos(w0)
        val a0 = 1.0 + alpha
        b0 = (((1.0 + c) / 2.0) / a0).toFloat()
        b1 = ((-(1.0 + c)) / a0).toFloat()
        b2 = (((1.0 + c) / 2.0) / a0).toFloat()
        a1 = ((-2.0 * c) / a0).toFloat()
        a2 = ((1.0 - alpha) / a0).toFloat()
    }

    /** Returns a NEW enhanced buffer; the input is not modified. */
    fun process(pcm: ByteArray): ByteArray {
        val n = pcm.size / 2
        if (n == 0) return pcm

        // 1. decode + high-pass
        val samples = FloatArray(n)
        var sumSq = 0.0
        for (i in 0 until n) {
            val lo = pcm[i * 2].toInt() and 0xFF
            val hi = pcm[i * 2 + 1].toInt()
            val x = ((hi shl 8) or lo).toShort().toFloat()
            val y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            x2 = x1; x1 = x
            y2 = y1; y1 = y
            samples[i] = y
            sumSq += y * y
        }
        val rms = sqrt(sumSq / n).toFloat()

        // 2. noise floor: drops fast to quiet levels, creeps up slowly
        noiseFloor = if (rms < noiseFloor) {
            noiseFloor * 0.5f + rms * 0.5f
        } else {
            noiseFloor + (rms - noiseFloor) * 0.0005f
        }.coerceAtLeast(20f)

        // 3. AGC: decide the gain for this chunk
        val speechThreshold = maxOf(MIN_SPEECH_RMS, noiseFloor * 2.5f)
        val previousGain = gain
        gain = if (rms > speechThreshold) {
            val desired = (TARGET_RMS / rms).coerceIn(1f, MAX_GAIN)
            val coef = if (desired < gain) ATTACK else RELEASE
            gain + (desired - gain) * coef
        } else {
            // silence / background only: do not chase the noise, drift to idle gain
            gain + (IDLE_GAIN - gain) * IDLE_RELEASE
        }

        // 4. apply with per-sample gain ramp (no clicks) + soft limiter
        val out = ByteArray(n * 2)
        for (i in 0 until n) {
            val g = previousGain + (gain - previousGain) * (i + 1) / n
            var v = samples[i] * g
            val a = abs(v)
            if (a > LIMITER_KNEE) {
                val over = tanh((a - LIMITER_KNEE) / (32767f - LIMITER_KNEE))
                v = (if (v < 0) -1f else 1f) * (LIMITER_KNEE + (32767f - LIMITER_KNEE) * over)
            }
            val s = v.toInt().coerceIn(-32768, 32767)
            out[i * 2] = (s and 0xFF).toByte()
            out[i * 2 + 1] = ((s shr 8) and 0xFF).toByte()
        }
        return out
    }
}
