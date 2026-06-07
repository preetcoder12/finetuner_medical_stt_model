package com.yourapp.medicalstt

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlinx.coroutines.*

class AudioRecorder(private val onChunkReady: (FloatArray, Boolean) -> Unit) {

    private val SAMPLE_RATE = 16000
    private val CHANNEL = AudioFormat.CHANNEL_IN_MONO
    private val ENCODING = AudioFormat.ENCODING_PCM_16BIT
    private val BUFFER_SIZE = AudioRecord.getMinBufferSize(SAMPLE_RATE, CHANNEL, ENCODING)

    private var recorder: AudioRecord? = null
    private var recordingJob: Job? = null
    var isRecording = false

    @SuppressLint("MissingPermission")
    fun start(scope: CoroutineScope) {
        recorder = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            SAMPLE_RATE, CHANNEL, ENCODING, BUFFER_SIZE * 4
        )
        recorder?.startRecording()
        isRecording = true

        recordingJob = scope.launch(Dispatchers.IO) {
            val buffer = ShortArray(BUFFER_SIZE)
            val accumulated = mutableListOf<Short>()
            
            // VAD parameters
            val RMS_THRESHOLD = 0.015f
            val SILENCE_DURATION_MS = 500L
            val MIN_CHUNK_SAMPLES = SAMPLE_RATE / 2 // 0.5 seconds
            
            var lastActiveTime = System.currentTimeMillis()
            var lastPartialTime = System.currentTimeMillis()
            var isSpeaking = false

            while (isActive && isRecording) {
                val read = recorder?.read(buffer, 0, BUFFER_SIZE) ?: break
                if (read > 0) {
                    val floatBuffer = buffer.take(read).map { it / 32768f }
                    
                    var sumSq = 0.0f
                    for (f in floatBuffer) sumSq += f * f
                    val rms = kotlin.math.sqrt(sumSq / floatBuffer.size.toFloat())
                    
                    val now = System.currentTimeMillis()
                    
                    synchronized(accumulated) {
                        if (rms > RMS_THRESHOLD) {
                            if (!isSpeaking) {
                                isSpeaking = true
                                lastPartialTime = now // initialize partial timer
                            }
                            lastActiveTime = now
                        }
                        
                        if (isSpeaking) {
                            accumulated.addAll(buffer.take(read).toList())
                            
                            // Emit partial continuous updates every 1.0 seconds
                            if (now - lastPartialTime > 1000L) {
                                if (accumulated.size >= MIN_CHUNK_SAMPLES) {
                                    val floats = accumulated.map { it / 32768f }.toFloatArray()
                                    // Let the UI know it's a partial chunk
                                    onChunkReady(floats, false)
                                }
                                lastPartialTime = now
                            }
                            
                            // If silent for 1 second OR continuous speech exceeds 8 seconds, send FINAL chunk
                            if (now - lastActiveTime > SILENCE_DURATION_MS || accumulated.size >= SAMPLE_RATE * 8) {
                                if (accumulated.size >= MIN_CHUNK_SAMPLES) {
                                    val floats = accumulated.map { it / 32768f }.toFloatArray()
                                    onChunkReady(floats, true)
                                }
                                
                                if (now - lastActiveTime > SILENCE_DURATION_MS) {
                                    accumulated.clear()
                                    isSpeaking = false
                                } else {
                                    // Forced chunk rotation due to 8s limit.
                                    // Keep a 500ms overlap buffer so words aren't cut mid-phoneme.
                                    val overlapSamples = SAMPLE_RATE / 2
                                    val keep = accumulated.takeLast(overlapSamples)
                                    accumulated.clear()
                                    accumulated.addAll(keep)
                                    // Keep isSpeaking = true
                                }
                            }
                        }
                    }
                }
            }
            
            // Flush any remaining accumulated audio when recording stops
            if (accumulated.size >= MIN_CHUNK_SAMPLES) {
                val floats = accumulated.map { it / 32768f }.toFloatArray()
                onChunkReady(floats, true)
            }
            accumulated.clear()
        }
    }

    fun stop(): FloatArray? {
        isRecording = false
        // DO NOT CANCEL recordingJob IMMEDIATELY so it can flush the last chunk
        try {
            recorder?.stop()
        } catch (e: Exception) {
            e.printStackTrace()
        }
        try {
            recorder?.release()
        } catch (e: Exception) {
            e.printStackTrace()
        }
        recorder = null
        return null
    }
}
