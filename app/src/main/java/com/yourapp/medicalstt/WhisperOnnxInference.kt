package com.yourapp.medicalstt

import ai.onnxruntime.*
import android.content.Context
import android.util.Log
import java.nio.FloatBuffer
import kotlin.math.*

class WhisperOnnxInference(private val context: Context) {

    private val env = OrtEnvironment.getEnvironment()
    // Encoder requires dynamic shapes, which crashes XNNPACK's Conv layers
    private val encoderSessionOptions = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(4)
        addConfigEntry("session.intra_op.allow_spinning", "0")
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    }
    
    // Decoder gets XNNPACK for maximum speed
    private val decoderSessionOptions = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(4)
        addConfigEntry("session.intra_op.allow_spinning", "0")
        addXnnpack(mapOf("intra_op_num_threads" to "4"))
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    }

    private val encoderSession: OrtSession
    private val decoderSession: OrtSession
    private val decoderWithPastSession: OrtSession
    private val tokenizer: WhisperTokenizer
    private val melFilters: Array<FloatArray>
    private val window: FloatArray

    // Whisper audio constants
    private val SAMPLE_RATE = 16000
    private val N_FFT = 400
    private val HOP_LENGTH = 160
    private val N_MELS = 80
    private val CHUNK_LENGTH = 30  // seconds
    private val N_SAMPLES = SAMPLE_RATE * CHUNK_LENGTH   // 480000
    private val N_FRAMES = N_SAMPLES / HOP_LENGTH        // 3000

    // Precomputed DFT tables to perform 400-point STFT correctly without radix-2 constraints
    private val cosTable: Array<FloatArray>
    private val sinTable: Array<FloatArray>

    init {
        encoderSession = loadModel("encoder_model_int8.onnx", encoderSessionOptions)
        decoderSession = loadModel("decoder_model_int8.onnx", decoderSessionOptions)
        decoderWithPastSession = loadModel("decoder_with_past_model_int8.onnx", decoderSessionOptions)
        tokenizer = WhisperTokenizer(context)

        // Load mel filters from assets
        melFilters = context.assets.open("mel_filters.txt").bufferedReader().useLines { lines ->
            val filterList = mutableListOf<FloatArray>()
            lines.forEach { line ->
                val parts = line.trim().split(Regex("\\s+"))
                if (parts.size >= 201) {
                    filterList.add(FloatArray(201) { k -> parts[k].toFloat() })
                }
            }
            filterList.toTypedArray()
        }

        // Precompute Hann window
        window = FloatArray(N_FFT) { i ->
            (0.5 * (1 - cos(2 * PI * i / N_FFT))).toFloat()
        }

        // Precompute DFT tables for size N_FFT = 400
        val nFftHalf = N_FFT / 2 + 1  // 201 bins
        cosTable = Array(nFftHalf) { k ->
            FloatArray(N_FFT) { n ->
                cos(2 * PI * k * n / N_FFT).toFloat()
            }
        }
        sinTable = Array(nFftHalf) { k ->
            FloatArray(N_FFT) { n ->
                -sin(2 * PI * k * n / N_FFT).toFloat()
            }
        }
    }

    private fun loadModel(name: String, options: OrtSession.SessionOptions): OrtSession {
        val bytes = context.assets.open(name).readBytes()
        return env.createSession(bytes, options)
    }

    /** Main entry point — pass raw 16kHz PCM float array, get transcription */
    fun transcribe(audioSamples: FloatArray, maxNewTokens: Int = 447, initialPrompt: String = "", onProgress: ((String) -> Unit)? = null): String {
        val audioSeconds = audioSamples.size / 16000f
        val dynamicMaxTokens = minOf(447, (audioSeconds * 15 + 20).toInt())
        
        Log.d("WhisperONNX", "transcribe() started with ${audioSamples.size} audio samples")
        // 1. Compute log-mel spectrogram
        val melFeatures = computeLogMelSpectrogram(audioSamples)  // [1, 80, 3000]

        // 2. Run encoder
        val encoderOutput = runEncoder(melFeatures)  // cross-attention hidden states

        // 3. Autoregressive decode
        val outputTokens = decode(encoderOutput, dynamicMaxTokens, initialPrompt, onProgress)
        Log.d("WhisperONNX", "transcribe() finished. Generated ${outputTokens.size} tokens.")

        // 4. Decode token IDs to text
        val resultText = tokenizer.decode(outputTokens)
        
        // Remove noise tags like [BLANK_AUDIO] or [thunder] and trailing punctuation loops
        var cleanedText = resultText.replace(Regex("\\[.*?\\]"), "").replace(Regex("\\(.*?\\)"), "")
        cleanedText = cleanedText.replace(Regex("\\.+$"), ".").trim()
        
        Log.d("WhisperONNX", "transcribe() decoded text: '$cleanedText'")
        return cleanedText
    }

    // ── Audio preprocessing ──────────────────────────────────────────────────

    private fun computeLogMelSpectrogram(audio: FloatArray): Array<Array<FloatArray>> {
        Log.d("WhisperONNX", "computeLogMelSpectrogram() starting")

        // STFT → power spectrum using precomputed DFT
        val numFrames = (N_SAMPLES - N_FFT) / HOP_LENGTH + 1
        val powerSpec = Array(numFrames) { FloatArray(N_FFT / 2 + 1) }
        val nFftHalf = N_FFT / 2 + 1
        val frame = FloatArray(N_FFT)

        // Only compute for active frames containing actual audio samples (saves ~83% computation on 5s chunks)
        val activeFrames = if (audio.isEmpty()) 0 else minOf(numFrames, (audio.size - 1) / HOP_LENGTH + 1)

        for (f in 0 until activeFrames) {
            val start = f * HOP_LENGTH
            for (i in 0 until N_FFT) {
                val idx = start + i
                frame[i] = if (idx < audio.size) audio[idx] * window[i] else 0f
            }

            for (k in 0 until nFftHalf) {
                var real = 0f
                var imag = 0f
                val cosRow = cosTable[k]
                val sinRow = sinTable[k]
                for (n in 0 until N_FFT) {
                    val x = frame[n]
                    real += x * cosRow[n]
                    imag += x * sinRow[n]
                }
                powerSpec[f][k] = real * real + imag * imag
            }
        }

        // Mel filterbank (only compute sum for active frames to save computation)
        val melSpec = Array(N_MELS) { m ->
            FloatArray(numFrames) { f ->
                if (f < activeFrames) {
                    var sum = 0f
                    val filter = melFilters[m]
                    val spec = powerSpec[f]
                    for (k in filter.indices) {
                        sum += filter[k] * spec[k]
                    }
                    sum
                } else {
                    0f
                }
            }
        }

        // Log mel, clamp to max - 8
        val logMel = Array(N_MELS) { m ->
            FloatArray(numFrames) { f ->
                if (f < activeFrames) {
                    log10(maxOf(melSpec[m][f], 1e-10f))
                } else {
                    -10f
                }
            }
        }

        // Find max value in logMel without dynamic list/object allocations
        var maxVal = -Float.MAX_VALUE
        for (m in 0 until N_MELS) {
            val row = logMel[m]
            for (f in 0 until numFrames) {
                if (row[f] > maxVal) {
                    maxVal = row[f]
                }
            }
        }
        if (maxVal == -Float.MAX_VALUE) maxVal = 0f

        val clamped = Array(N_MELS) { m ->
            val limit = maxVal - 8f
            val row = logMel[m]
            FloatArray(numFrames) { f -> maxOf(row[f], limit) }
        }

        // Normalize to [-1, 1]
        val normalized = Array(N_MELS) { m ->
            val row = clamped[m]
            FloatArray(numFrames) { f -> (row[f] + 4f) / 4f }
        }

        // Return dynamic frames exactly matching the active audio length
        // We ensure minimum of 1 frame so ONNX doesn't crash on empty input
        val finalFrames = maxOf(activeFrames, 1)
        return Array(1) { Array(N_MELS) { m ->
            val row = normalized[m]
            FloatArray(finalFrames) { f ->
                row[f]
            }
        }}
    }

    // ── Encoder ─────────────────────────────────────────────────────────────

    private fun runEncoder(melFeatures: Array<Array<FloatArray>>): OnnxTensor {
        Log.d("WhisperONNX", "runEncoder() starting")
        val numFrames = melFeatures[0][0].size
        val flat = FloatArray(1 * N_MELS * numFrames)
        for (m in 0 until N_MELS)
            for (f in 0 until numFrames)
                flat[m * numFrames + f] = melFeatures[0][m][f]

        val inputTensor = OnnxTensor.createTensor(
            env, FloatBuffer.wrap(flat), longArrayOf(1, N_MELS.toLong(), numFrames.toLong())
        )
        val result = encoderSession.run(mapOf("input_features" to inputTensor))
        Log.d("WhisperONNX", "runEncoder() completed")
        inputTensor.close()
        return result[0] as OnnxTensor
    }

    // ── Decoder (greedy, with past KV caching) ───────────────────────────────

    private fun decode(encoderOutput: OnnxTensor, maxNewTokens: Int, initialPrompt: String = "", onProgress: ((String) -> Unit)? = null): List<Int> {
        Log.d("WhisperONNX", "decode() starting")
        val tk = tokenizer
        
        var promptTokens = longArrayOf()
        if (initialPrompt.isNotBlank()) {
            promptTokens = tk.encode(" $initialPrompt").map { it.toLong() }.toLongArray()
        }

        // Forced prefix: <|startofprev|> [prompt] <|startoftranscript|><|en|><|transcribe|><|notimestamps|>
        val prefix = if (promptTokens.isNotEmpty()) {
            longArrayOf(50361L) + promptTokens + longArrayOf(
                tk.SOT.toLong(), tk.LANG_EN.toLong(),
                tk.TASK_TRANSCRIBE.toLong(), tk.NO_TIMESTAMPS.toLong()
            )
        } else {
            longArrayOf(
                tk.SOT.toLong(), tk.LANG_EN.toLong(),
                tk.TASK_TRANSCRIBE.toLong(), tk.NO_TIMESTAMPS.toLong()
            )
        }
        val generatedTokens = mutableListOf<Int>()
        var inputIds = prefix

        val numLayers = 12

        // Run step 0 using the decoderSession (without past)
        Log.d("WhisperONNX", "decode() running step 0 (without past)")
        val step0IdsTensor = OnnxTensor.createTensor(env, arrayOf(inputIds))
        val step0Inputs = mapOf(
            "input_ids" to step0IdsTensor,
            "encoder_hidden_states" to encoderOutput
        )
        val step0Result = decoderSession.run(step0Inputs)
        step0IdsTensor.close()

        // Extract logits and first token
        val logitsTensor = step0Result[0] as OnnxTensor
        val logits = extractLastTokenLogits(logitsTensor)
        val nextToken = logits.argmax()
        Log.d("WhisperONNX", "decode() step 0 token: $nextToken ('${tk.decode(listOf(nextToken))}')")

        if (nextToken == tk.EOT) {
            step0Result.close()
            encoderOutput.close()
            return generatedTokens
        }

        generatedTokens.add(nextToken)
        invokeCleanProgress(generatedTokens, onProgress)
        inputIds = longArrayOf(nextToken.toLong())

        // Save the cross-attention Key and Value tensors from step0Result
        val encoderKVList = mutableListOf<OnnxTensor>()
        val decoderKVList = mutableListOf<OnnxTensor>()
        for (layer in 0 until numLayers) {
            val encKeyName = "present.$layer.encoder.key"
            val encValName = "present.$layer.encoder.value"
            val decKeyName = "present.$layer.decoder.key"
            val decValName = "present.$layer.decoder.value"

            val encKeyVal = step0Result.get(encKeyName).get() as OnnxTensor
            val encValVal = step0Result.get(encValName).get() as OnnxTensor
            val decKeyVal = step0Result.get(decKeyName).get() as OnnxTensor
            val decValVal = step0Result.get(decValName).get() as OnnxTensor

            // Clone encoder key
            val encKeyBuf = encKeyVal.floatBuffer
            encKeyBuf.rewind()
            val encKeyCopy = FloatBuffer.allocate(encKeyBuf.capacity())
            encKeyCopy.put(encKeyBuf)
            encKeyCopy.rewind()
            encoderKVList.add(OnnxTensor.createTensor(env, encKeyCopy, encKeyVal.info.shape))

            // Clone encoder value
            val encValBuf = encValVal.floatBuffer
            encValBuf.rewind()
            val encValCopy = FloatBuffer.allocate(encValBuf.capacity())
            encValCopy.put(encValBuf)
            encValCopy.rewind()
            encoderKVList.add(OnnxTensor.createTensor(env, encValCopy, encValVal.info.shape))

            // Clone decoder key
            val decKeyBuf = decKeyVal.floatBuffer
            decKeyBuf.rewind()
            val decKeyCopy = FloatBuffer.allocate(decKeyBuf.capacity())
            decKeyCopy.put(decKeyBuf)
            decKeyCopy.rewind()
            decoderKVList.add(OnnxTensor.createTensor(env, decKeyCopy, decKeyVal.info.shape))

            // Clone decoder value
            val decValBuf = decValVal.floatBuffer
            decValBuf.rewind()
            val decValCopy = FloatBuffer.allocate(decValBuf.capacity())
            decValCopy.put(decValBuf)
            decValCopy.rewind()
            decoderKVList.add(OnnxTensor.createTensor(env, decValCopy, decValVal.info.shape))
        }

        step0Result.close()

        var currentResult: OrtSession.Result? = null
        var lastDecoderKVList = decoderKVList
        var decoderKVClosed = false

        for (step in 0 until maxNewTokens - 1) {
            val idsTensor = OnnxTensor.createTensor(env, arrayOf(inputIds))
            val inputs = mutableMapOf<String, OnnxTensor>(
                "input_ids" to idsTensor
            )

            for (layer in 0 until numLayers) {
                val decKeyName = "past_key_values.$layer.decoder.key"
                val decValName = "past_key_values.$layer.decoder.value"
                val encKeyName = "past_key_values.$layer.encoder.key"
                val encValName = "past_key_values.$layer.encoder.value"

                inputs[encKeyName] = encoderKVList[2 * layer]
                inputs[encValName] = encoderKVList[2 * layer + 1]

                if (step == 0) {
                    inputs[decKeyName] = lastDecoderKVList[2 * layer]
                    inputs[decValName] = lastDecoderKVList[2 * layer + 1]
                } else {
                    val presentKeyName = "present.$layer.decoder.key"
                    val presentValName = "present.$layer.decoder.value"

                    val optionalKey = currentResult!!.get(presentKeyName)
                    val optionalVal = currentResult!!.get(presentValName)

                    if (optionalKey.isPresent && optionalVal.isPresent) {
                        inputs[decKeyName] = optionalKey.get() as OnnxTensor
                        inputs[decValName] = optionalVal.get() as OnnxTensor
                    }
                }
            }

            val nextResult = decoderWithPastSession.run(inputs)
            idsTensor.close()

            val stepLogitsTensor = nextResult[0] as OnnxTensor
            val stepLogits = extractLastTokenLogits(stepLogitsTensor)
            val stepNextToken = stepLogits.argmax()
            Log.d("WhisperONNX", "decode() step $step token: $stepNextToken ('${tk.decode(listOf(stepNextToken))}')")

            if (step == 0) {
                lastDecoderKVList.forEach { it.close() }
                decoderKVClosed = true
            } else {
                currentResult?.close()
            }

            currentResult = nextResult

            if (stepNextToken == tk.EOT) break

            // Check for single-token repetition loop (e.g. repeating dots or spaces)
            val seqSize = generatedTokens.size
            if (seqSize >= 3) {
                if (stepNextToken == generatedTokens[seqSize - 1] &&
                    stepNextToken == generatedTokens[seqSize - 2] &&
                    stepNextToken == generatedTokens[seqSize - 3]) {
                    Log.d("WhisperONNX", "decode() detected single-token repetition loop. Terminating.")
                    break
                }
            }

            // Check for N-gram repetition loops (catch phrases up to 50 tokens long)
            val maxN = minOf(50, seqSize / 2)
            var foundLoop = false
            for (n in 2..maxN) {
                var isRepeating = true
                for (i in 0 until n) {
                    if (generatedTokens[seqSize - n + i] != generatedTokens[seqSize - 2 * n + i]) {
                        isRepeating = false
                        break
                    }
                }
                if (isRepeating) {
                    // Double check it's a true loop by making sure it repeats 3 times if n <= 4
                    if (n <= 4 && seqSize >= 3 * n) {
                        var repeats3 = true
                        for (i in 0 until n) {
                            if (generatedTokens[seqSize - n + i] != generatedTokens[seqSize - 3 * n + i]) {
                                repeats3 = false
                                break
                            }
                        }
                        if (!repeats3) isRepeating = false
                    }
                    if (isRepeating) {
                        Log.d("WhisperONNX", "decode() detected N-gram repetition loop of size $n. Terminating.")
                        // Remove the duplicated sequence that was already added in previous steps
                        for (j in 0 until n) {
                            generatedTokens.removeAt(generatedTokens.size - 1)
                        }
                        foundLoop = true
                        break
                    }
                }
            }
            if (foundLoop) break

            generatedTokens.add(stepNextToken)
            invokeCleanProgress(generatedTokens, onProgress)
            inputIds = longArrayOf(stepNextToken.toLong())
        }

        encoderOutput.close()
        currentResult?.close()
        encoderKVList.forEach { it.close() }
        if (!decoderKVClosed) {
            lastDecoderKVList.forEach { it.close() }
        }

        return generatedTokens
    }

    private fun invokeCleanProgress(tokens: List<Int>, onProgress: ((String) -> Unit)?) {
        if (onProgress == null) return
        var text = tokenizer.decode(tokens)
        text = text.replace(Regex("\\[.*?\\]"), "").replace(Regex("\\(.*?\\)"), "")
        text = text.replace(Regex("\\[[^\\]]*$"), "").replace(Regex("\\([^\\)]*$"), "")
        onProgress.invoke(text)
    }

    private fun extractLastTokenLogits(tensor: OnnxTensor): FloatArray {
        // tensor shape: [1, seq_len, vocab_size]
        val shape = tensor.info.shape
        val seqLen = shape[1].toInt()
        val vocabSize = shape[2].toInt()
        
        // Safely extract floats from direct byte buffer
        val buffer = tensor.floatBuffer
        buffer.rewind()
        val flat = FloatArray(buffer.remaining())
        buffer.get(flat)
        
        val start = (seqLen - 1) * vocabSize
        return flat.sliceArray(start until start + vocabSize)
    }

    private fun FloatArray.argmax(): Int {
        var maxIdx = 0
        for (i in 1 until size) if (this[i] > this[maxIdx]) maxIdx = i
        return maxIdx
    }

    fun close() {
        encoderSession.close()
        decoderSession.close()
        decoderWithPastSession.close()
        env.close()
    }
}
