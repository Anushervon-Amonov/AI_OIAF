package com.anushervon.aioiaf

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.ByteArrayOutputStream

class BpeTokenizer(context: Context) {

    private val tokenizerFile = File(
        context.applicationContext.filesDir,
        "tokenizer.json"
    )

    private val vocab: Map<String, Int>
    private val idToToken: Map<Int, String>
    private val mergeRanks: Map<Pair<String, String>, Int>
    private val specialTokens: Map<String, Int>
    private val specialTokensById: Map<Int, String>

    private val byteEncoder = HashMap<Int, Char>()
    private val byteDecoder = HashMap<Char, Int>()

    private val preTokenPattern = Regex(
        """(?i:'s|'t|'re|'ve|'m|'ll|'d)|""" +
        """[^\r\n\p{L}\p{N}]?\p{L}+|""" +
        """\p{N}{1,3}|""" +
        """ ?[^\s\p{L}\p{N}]+[\r\n]*|""" +
        """\s*[\r\n]+|""" +
        """\s+(?!\S)|\s+"""
    )

    init {
        require(tokenizerFile.isFile && tokenizerFile.length() > 0L) {
            "tokenizer.json не найден: ${tokenizerFile.absolutePath}"
        }

        val json = tokenizerFile.bufferedReader(Charsets.UTF_8).use {
            JSONObject(it.readText())
        }

        val model = json.getJSONObject("model")
        val vocabJson = model.getJSONObject("vocab")

        vocab = buildMap {
            val keys = vocabJson.keys()

            while (keys.hasNext()) {
                val key = keys.next()
                put(key, vocabJson.getInt(key))
            }
        }

        idToToken = vocab.entries.associate { (token, id) ->
            id to token
        }

        val mergesJson = model.optJSONArray("merges")
            ?: JSONArray()

        val ranks = HashMap<Pair<String, String>, Int>()

        for (i in 0 until mergesJson.length()) {
            val merge = mergesJson.get(i)

            val pair = when (merge) {
                is String -> {
                    val separator = merge.indexOf(' ')

                    require(separator > 0) {
                        "Некорректная BPE merge-запись: $merge"
                    }

                    merge.substring(0, separator) to
                        merge.substring(separator + 1)
                }

                is JSONArray -> {
                    require(merge.length() == 2) {
                        "Некорректная BPE merge-запись"
                    }

                    merge.getString(0) to merge.getString(1)
                }

                else -> error("Неизвестный формат BPE merge")
            }

            ranks[pair] = i
        }

        mergeRanks = ranks

        val added = json.optJSONArray("added_tokens")
            ?: JSONArray()

        val specials = HashMap<String, Int>()

        for (i in 0 until added.length()) {
            val item = added.getJSONObject(i)

            if (item.optBoolean("special", false)) {
                specials[item.getString("content")] =
                    item.getInt("id")
            }
        }

        specialTokens = specials
        specialTokensById = specials.entries.associate {
            it.value to it.key
        }

        initializeByteMapping()
    }

    private fun initializeByteMapping() {
        val bytes = ArrayList<Int>()

        for (i in 33..126) bytes.add(i)
        for (i in 161..172) bytes.add(i)
        for (i in 174..255) bytes.add(i)

        val chars = bytes.toMutableList()
        var extra = 0

        for (b in 0..255) {
            if (b !in bytes) {
                bytes.add(b)
                chars.add(256 + extra)
                extra++
            }
        }

        for (i in bytes.indices) {
            val byte = bytes[i]
            val char = chars[i].toChar()

            byteEncoder[byte] = char
            byteDecoder[char] = byte
        }
    }

    fun getVocabSize(): Int = vocab.size

    fun getTokenId(token: String): Int? {
        return specialTokens[token] ?: vocab[token]
    }

    fun encode(text: String): IntArray {
        if (text.isEmpty()) return intArrayOf()

        val result = ArrayList<Int>()
        var position = 0

        while (position < text.length) {
            val special = findNextSpecial(text, position)

            val end = special?.first ?: text.length

            if (end > position) {
                encodeOrdinaryText(
                    text.substring(position, end),
                    result
                )
            }

            if (special != null) {
                result.add(specialTokens.getValue(special.second))
                position = end + special.second.length
            } else {
                position = text.length
            }
        }

        return result.toIntArray()
    }

    private fun findNextSpecial(
        text: String,
        start: Int
    ): Pair<Int, String>? {
        var bestPosition = -1
        var bestToken: String? = null

        for (token in specialTokens.keys) {
            val index = text.indexOf(token, start)

            if (index >= 0 &&
                (bestPosition < 0 ||
                    index < bestPosition ||
                    (index == bestPosition &&
                        token.length > bestToken!!.length))
            ) {
                bestPosition = index
                bestToken = token
            }
        }

        return if (bestPosition >= 0) {
            bestPosition to bestToken!!
        } else {
            null
        }
    }

    private fun encodeOrdinaryText(
        text: String,
        output: MutableList<Int>
    ) {
        for (match in preTokenPattern.findAll(text)) {
            val encoded = encodeBytes(match.value)
            val pieces = applyBpe(encoded)

            for (piece in pieces) {
                val id = vocab[piece]
                    ?: throw IllegalArgumentException(
                        "Токен отсутствует в словаре Qwen: $piece"
                    )

                output.add(id)
            }
        }
    }

    private fun encodeBytes(text: String): String {
        val bytes = text.toByteArray(Charsets.UTF_8)
        val result = StringBuilder(bytes.size)

        for (byte in bytes) {
            val unsigned = byte.toInt() and 0xFF

            result.append(
                byteEncoder[unsigned]
                    ?: error("Неизвестный байт: $unsigned")
            )
        }

        return result.toString()
    }

    private fun applyBpe(token: String): List<String> {
        val pieces = token.map { it.toString() }.toMutableList()

        while (pieces.size > 1) {
            var bestIndex = -1
            var bestRank = Int.MAX_VALUE

            for (i in 0 until pieces.size - 1) {
                val pair = pieces[i] to pieces[i + 1]
                val rank = mergeRanks[pair] ?: continue

                if (rank < bestRank) {
                    bestRank = rank
                    bestIndex = i
                }
            }

            if (bestIndex < 0) break

            pieces[bestIndex] =
                pieces[bestIndex] + pieces[bestIndex + 1]

            pieces.removeAt(bestIndex + 1)
        }

        return pieces
    }

    fun decode(tokenIds: IntArray): String {
        val result = StringBuilder()
        val bytes = ByteArrayOutputStream()

        fun flushBytes() {
            if (bytes.size() > 0) {
                result.append(
                    bytes.toByteArray().toString(Charsets.UTF_8)
                )
                bytes.reset()
            }
        }

        for (id in tokenIds) {
            val special = specialTokensById[id]

            if (special != null) {
                flushBytes()
                result.append(special)
                continue
            }

            val token = idToToken[id]
                ?: continue

            for (char in token) {
                val byte = byteDecoder[char]

                if (byte != null) {
                    bytes.write(byte)
                } else {
                    flushBytes()
                    result.append(char)
                }
            }
        }

        flushBytes()
        return result.toString()
    }

    fun decodeSingleToken(tokenId: Int): String {
        return decode(intArrayOf(tokenId))
    }
}