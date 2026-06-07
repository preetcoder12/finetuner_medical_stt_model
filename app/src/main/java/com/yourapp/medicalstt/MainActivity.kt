package com.yourapp.medicalstt

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.os.Bundle
import android.text.Spannable
import android.text.SpannableString
import android.text.SpannableStringBuilder
import android.text.style.ForegroundColorSpan
import android.text.style.StyleSpan
import android.util.Log
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.google.android.material.floatingactionbutton.FloatingActionButton
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

class MainActivity : AppCompatActivity() {

    private lateinit var whisper: WhisperOnnxInference
    private lateinit var recorder: AudioRecorder
    private lateinit var tvTranscript: TextView
    private lateinit var tvStatus: TextView
    private lateinit var btnRecord: FloatingActionButton
    private lateinit var btnClear: Button
    private lateinit var btnCopy: Button
    private val fullTranscript = StringBuilder()
    private val transcriptionMutex = Mutex()

    private val RECORD_AUDIO_REQUEST_CODE = 100

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvTranscript = findViewById(R.id.tvTranscript)
        tvStatus = findViewById(R.id.tvStatus)
        btnRecord = findViewById(R.id.btnRecord)
        btnClear = findViewById(R.id.btnClear)
        btnCopy = findViewById(R.id.btnCopy)

        // Disable buttons until model is initialized
        btnRecord.isEnabled = false
        btnRecord.alpha = 0.5f

        // Init model in background
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                whisper = WhisperOnnxInference(this@MainActivity)
                withContext(Dispatchers.Main) {
                    btnRecord.isEnabled = true
                    btnRecord.alpha = 1.0f
                    tvStatus.text = "Model ready!"
                    Toast.makeText(this@MainActivity, "Whisper model loaded!", Toast.LENGTH_SHORT).show()
                }
            } catch (e: Exception) {
                e.printStackTrace()
                withContext(Dispatchers.Main) {
                    tvStatus.text = "Failed to load model: ${e.message}"
                    Toast.makeText(this@MainActivity, "Model initialization failed!", Toast.LENGTH_LONG).show()
                }
            }
        }

        recorder = AudioRecorder { audioChunk, isFinal ->
            Log.d("PulseSTT", "Audio chunk received: ${audioChunk.size} samples (${audioChunk.size / 16000f}s), isFinal: $isFinal")
            // Process the audio chunk sequentially in background
            lifecycleScope.launch(Dispatchers.Default) {
                transcriptionMutex.withLock {
                    val rms = calculateRms(audioChunk)
                    if (rms < 0.015f) return@withLock

                    withContext(Dispatchers.Main) {
                        tvStatus.text = "Transcribing audio..."
                    }
                    
                    val text = whisper.transcribe(audioChunk) { progressText ->
                        lifecycleScope.launch(Dispatchers.Main) {
                            val cleanedProgressText = removeConsecutiveDuplicates(progressText)
                            if (isMeaningfulTranscript(cleanedProgressText)) {
                                val delta = extractWordDelta(cleanedProgressText, fullTranscript.toString())
                                val builder = SpannableStringBuilder(fullTranscript.toString())
                                if (delta.isNotBlank()) {
                                    if (builder.isNotEmpty() && !builder.endsWith(" ")) builder.append(" ")
                                    val partialSpan = SpannableString(delta)
                                    partialSpan.setSpan(ForegroundColorSpan(Color.GRAY), 0, delta.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                                    partialSpan.setSpan(StyleSpan(Typeface.ITALIC), 0, delta.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                                    builder.append(partialSpan)
                                }
                                tvTranscript.text = builder
                            }
                        }
                    }
                    
                    withContext(Dispatchers.Main) {
                        val cleanedText = removeConsecutiveDuplicates(text)
                        if (isMeaningfulTranscript(cleanedText)) {
                            val delta = extractWordDelta(cleanedText, fullTranscript.toString())
                            if (isFinal) {
                                if (delta.isNotBlank()) {
                                    if (fullTranscript.isNotEmpty() && !fullTranscript.endsWith(" ")) {
                                        fullTranscript.append(" ")
                                    }
                                    fullTranscript.append(delta)
                                }
                                tvTranscript.text = fullTranscript.toString()
                            } else {
                                // Update screen with styled partial text (Gray and Italic)
                                val builder = SpannableStringBuilder(fullTranscript.toString())
                                if (delta.isNotBlank()) {
                                    if (builder.isNotEmpty() && !builder.endsWith(" ")) builder.append(" ")
                                    val startSpan = builder.length
                                    builder.append(delta)
                                    builder.setSpan(ForegroundColorSpan(Color.GRAY), startSpan, builder.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                                    builder.setSpan(StyleSpan(Typeface.ITALIC), startSpan, builder.length, Spannable.SPAN_EXCLUSIVE_EXCLUSIVE)
                                }
                                tvTranscript.text = builder
                            }
                        }
                        if (recorder.isRecording) {
                            tvStatus.text = "Recording..."
                        } else {
                            tvStatus.text = "Model ready!"
                        }
                    }
                }
            }
        }

        btnRecord.setOnClickListener {
            if (!recorder.isRecording) {
                checkPermissionAndRecord()
            } else {
                stopRecording()
            }
        }

        btnClear.setOnClickListener {
            fullTranscript.clear()
            tvTranscript.text = "Your spoken words will appear here..."
            Toast.makeText(this, "Transcript cleared", Toast.LENGTH_SHORT).show()
        }

        btnCopy.setOnClickListener {
            val text = tvTranscript.text.toString()
            if (text.isNotEmpty() && text != "Your spoken words will appear here...") {
                val clipboard = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                val clip = ClipData.newPlainText("Medical Transcript", text)
                clipboard.setPrimaryClip(clip)
                Toast.makeText(this, "Transcript copied to clipboard!", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(this, "Nothing to copy", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun checkPermissionAndRecord() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
            != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(
                this,
                arrayOf(Manifest.permission.RECORD_AUDIO),
                RECORD_AUDIO_REQUEST_CODE
            )
            return
        }
        startRecording()
    }

    private fun startRecording() {
        try {
            recorder.start(lifecycleScope)
            tvStatus.text = "Recording..."
            btnRecord.imageTintList = ColorStateList.valueOf(ContextCompat.getColor(this, R.color.white))
            btnRecord.backgroundTintList = ColorStateList.valueOf(ContextCompat.getColor(this, R.color.accent_red))
        } catch (e: Exception) {
            e.printStackTrace()
            tvStatus.text = "Error starting recorder: ${e.message}"
        }
    }

    private fun stopRecording() {
        recorder.stop()
        tvStatus.text = "Model ready!"
        btnRecord.imageTintList = ColorStateList.valueOf(ContextCompat.getColor(this, R.color.white))
        btnRecord.backgroundTintList = ColorStateList.valueOf(ContextCompat.getColor(this, R.color.primary))
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == RECORD_AUDIO_REQUEST_CODE) {
            if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                startRecording()
            } else {
                Toast.makeText(this, "Microphone permission required for STT", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun isMeaningfulTranscript(text: String): Boolean {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return false

        // Skip purely punctuation string
        if (trimmed.all { !it.isLetterOrDigit() }) return false

        // Filter out common Whisper hallucinations when given short/empty dynamic audio
        val lower = trimmed.lowercase()
        val hallucinations = listOf(
            "my apologies", "my apologies.", "my apologies!", 
            "thank you", "thank you.", "thank you!", "thank you very much.",
            "bye", "bye.", "you", "you."
        )
        for (h in hallucinations) {
            // If the text is just a hallucination or repeating hallucinations
            if (lower.replace(h, "").trim().all { !it.isLetterOrDigit() }) {
                return false
            }
        }

        return true
    }

    private fun removeConsecutiveDuplicates(text: String): String {
        val words = text.trim().split(Regex("\\s+"))
        if (words.size < 2) return text

        val result = words.toMutableList()
        var i = 0
        while (i < result.size) {
            var maxPhraseLen = 0
            val maxCheckLen = (result.size - i) / 2
            
            for (len in 1..maxCheckLen) {
                var repeats = true
                for (j in 0 until len) {
                    val w1 = result[i + j].lowercase().replace(Regex("[^a-z0-9]"), "")
                    val w2 = result[i + len + j].lowercase().replace(Regex("[^a-z0-9]"), "")
                    if (w1 != w2 || w1.isEmpty()) {
                        repeats = false
                        break
                    }
                }
                if (repeats) {
                    maxPhraseLen = len
                }
            }
            
            if (maxPhraseLen > 0) {
                // Remove the duplicated phrase
                for (j in 0 until maxPhraseLen) {
                    result.removeAt(i + maxPhraseLen)
                }
                // Don't increment i, check again in case it repeats 3+ times
            } else {
                i++
            }
        }
        return result.joinToString(" ")
    }

    private fun tokenize(text: String): List<String> {
        val trimmed = text.trim()
        if (trimmed.isBlank()) return emptyList()
        return trimmed.split(Regex("\\s+")).filter { it.isNotBlank() }
    }

    private fun extractWordDelta(incoming: String, baseline: String): String {
        if (baseline.isBlank()) return incoming
        
        val incomingWords = tokenize(incoming)
        val baseWords = tokenize(baseline)
        
        if (incomingWords.isEmpty()) return ""
        if (baseWords.isEmpty()) return incoming
        
        val normIncoming = incomingWords.map { it.lowercase().replace(Regex("[^a-z0-9]"), "") }
        val normBase = baseWords.map { it.lowercase().replace(Regex("[^a-z0-9]"), "") }
        
        // 1. Primary Fuzzy Overlap Search: Suffix of baseline matching Prefix of incoming
        val maxSearchRange = minOf(normIncoming.size, normBase.size)
        var bestOverlapLength = 0
        var bestScore = 0.0f
        
        for (L in 1..maxSearchRange) {
            var matches = 0
            val baseStartIdx = normBase.size - L
            for (i in 0 until L) {
                if (normIncoming[i] == normBase[baseStartIdx + i]) {
                    matches++
                }
            }
            
            val isValid = when {
                matches == L -> true
                L >= 4 && matches >= L - 1 -> true
                L >= 8 && matches >= L - 2 -> true
                L >= 12 && matches >= L - 3 -> true
                else -> false
            }
            
            if (isValid) {
                val perfectBonus = if (matches == L) 0.5f else 0.0f
                val score = matches + perfectBonus
                if (score > bestScore) {
                    bestScore = score
                    bestOverlapLength = L
                }
            }
        }
        
        if (bestOverlapLength > 0) {
            return incomingWords.drop(bestOverlapLength).joinToString(" ").trim()
        }
        
        // 2. Secondary Containment Fallback: Prefix of incoming matches inside the end of baseline
        var containmentIndex = -1
        var K = 0
        if (normIncoming.size >= 2) {
            val baseWindowStart = maxOf(0, normBase.size - 20)
            val firstWord = normIncoming[0]
            val secondWord = normIncoming[1]
            for (i in normBase.size - 2 downTo baseWindowStart) {
                if (normBase[i] == firstWord && normBase[i + 1] == secondWord) {
                    containmentIndex = i
                    K = normBase.size - i
                    break
                }
            }
        }
        
        if (containmentIndex != -1 && K >= 2 && K <= incomingWords.size) {
            var containmentMatches = 0
            val baseStartIdx = normBase.size - K
            for (i in 0 until K) {
                if (normIncoming[i] == normBase[baseStartIdx + i]) {
                    containmentMatches++
                }
            }
            
            val containmentRatio = containmentMatches.toFloat() / K
            if (containmentRatio >= 0.75f) {
                return incomingWords.drop(K).joinToString(" ").trim()
            }
        }
        
        return incoming
    }

    private fun calculateRms(samples: FloatArray): Float {
        var sum = 0.0
        for (s in samples) {
            sum += s * s
        }
        return kotlin.math.sqrt(sum / samples.size).toFloat()
    }

    override fun onDestroy() {
        super.onDestroy()
        recorder.stop()
        if (::whisper.isInitialized) {
            whisper.close()
        }
    }
}
