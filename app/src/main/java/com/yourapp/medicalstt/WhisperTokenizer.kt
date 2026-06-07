package com.yourapp.medicalstt

import android.content.Context
import org.json.JSONObject

class WhisperTokenizer(context: Context) {

    private val encoder: Map<String, Int>
    private val decoder: Map<Int, String>
    private val bpeRanks: Map<Pair<String, String>, Int>

    // Special token IDs (Whisper base/small)
    val SOT = 50258        // <|startoftranscript|>
    val LANG_EN = 50259    // <|en|>
    val TASK_TRANSCRIBE = 50359  // <|transcribe|>
    val NO_TIMESTAMPS = 50363   // <|notimestamps|>
    val EOT = 50257        // <|endoftext|>

    init {
        val vocabJson = context.assets.open("vocab.json")
            .bufferedReader().readText()
        val vocabObj = JSONObject(vocabJson)
        val enc = mutableMapOf<String, Int>()
        vocabObj.keys().forEach { key -> enc[key] = vocabObj.getInt(key) }
        encoder = enc
        decoder = enc.entries.associate { (k, v) -> v to k }

        val mergesText = context.assets.open("merges.txt")
            .bufferedReader().readLines()
        val ranks = mutableMapOf<Pair<String, String>, Int>()
        mergesText.drop(1).forEachIndexed { i, line ->
            val parts = line.trim().split(" ")
            if (parts.size == 2) ranks[Pair(parts[0], parts[1])] = i
        }
        bpeRanks = ranks
    }

    fun encode(text: String): List<Int> {
        // Simple byte-level BPE encoding
        val tokens = mutableListOf<Int>()
        val words = text.trim().split(" ")
        for (word in words) {
            val bpeTokens = bpe("Ġ$word")
            bpeTokens.forEach { t -> encoder[t]?.let { tokens.add(it) } }
        }
        return tokens
    }

    fun decode(tokenIds: List<Int>): String {
        val sb = StringBuilder()
        tokenIds.forEach { id ->
            decoder[id]?.let { token ->
                sb.append(token.replace("Ġ", " ").replace("Ċ", "\n"))
            }
        }
        return sb.toString().trim()
    }

    private fun bpe(token: String): List<String> {
        if (token.length <= 1) return listOf(token)
        var word = token.map { it.toString() }.toMutableList()
        while (word.size > 1) {
            var minRank = Int.MAX_VALUE
            var bestPair: Pair<String, String>? = null
            for (i in 0 until word.size - 1) {
                val pair = Pair(word[i], word[i + 1])
                val rank = bpeRanks[pair] ?: Int.MAX_VALUE
                if (rank < minRank) { minRank = rank; bestPair = pair }
            }
            if (bestPair == null || minRank == Int.MAX_VALUE) break
            val newWord = mutableListOf<String>()
            var i = 0
            while (i < word.size) {
                if (i < word.size - 1 && word[i] == bestPair.first && word[i + 1] == bestPair.second) {
                    newWord.add(bestPair.first + bestPair.second); i += 2
                } else { newWord.add(word[i]); i++ }
            }
            word = newWord
        }
        return word
    }
}
