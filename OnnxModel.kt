package com.anushervon.aioiaf

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.nio.FloatBuffer
import java.nio.LongBuffer

class OnnxModel(
    context: Context,
    private val modelPath: String
) : Closeable {

    private val appContext = context.applicationContext
    private val env = OrtEnvironment.getEnvironment()
    private val options = OrtSession.SessionOptions()
    private val session = env.createSession(modelPath, options)
    private val tokenizer = BpeTokenizer(appContext)

    companion object {
        private const val LAYERS = 24
        private const val KV_HEADS = 2
        private const val HEAD_DIM = 64
        private const val VOCAB_SIZE = 151936
        private const val MAX_NEW_TOKENS = 256
        private const val REPETITION_PENALTY = 1.12f
private const val NO_REPEAT_NGRAM_SIZE: Int = 3
        
        private val EOS_IDS = setOf(151643, 151645)
    }

    @Synchronized
    fun generate(
        promptIds: IntArray,
        onToken: (Int) -> Unit = {}
    ): String {
        require(promptIds.isNotEmpty()) {
            "Запрос не должен быть пустым"
        }

        require(promptIds.size <= 512) {
            "Запрос слишком длинный: максимум 512 токенов"
        }

        val past = LinkedHashMap<String, OnnxTensor>()
        val generated = ArrayList<Int>()

        try {
            // Создаём пустой KV-кэш для первого прохода.
            for (layer in 0 until LAYERS) {
                for (kind in listOf("key", "value")) {
                    val name = "past_key_values.$layer.$kind"

                    past[name] = OnnxTensor.createTensor(
                        env,
                        FloatBuffer.allocate(0),
                        longArrayOf(
                            1L,
                            KV_HEADS.toLong(),
                            0L,
                            HEAD_DIM.toLong()
                        )
                    )
                }
            }

            var currentIds = promptIds.map { it.toLong() }.toLongArray()
            var pastLength = 0

            repeat(MAX_NEW_TOKENS) {
                val sequenceLength = currentIds.size
                val totalLength = pastLength + sequenceLength

                val idsTensor = longTensor(
                    currentIds,
                    longArrayOf(1L, sequenceLength.toLong())
                )

                val maskTensor = longTensor(
                    LongArray(totalLength) { 1L },
                    longArrayOf(1L, totalLength.toLong())
                )

                val positionsTensor = longTensor(
                    LongArray(sequenceLength) {
                        pastLength.toLong() + it
                    },
                    longArrayOf(1L, sequenceLength.toLong())
                )

                val inputs = HashMap<String, OnnxTensor>()
                inputs["input_ids"] = idsTensor
                inputs["attention_mask"] = maskTensor
                inputs["position_ids"] = positionsTensor
                inputs.putAll(past)

                val result = try {
                    session.run(inputs)
                } finally {
                    idsTensor.close()
                    maskTensor.close()
                    positionsTensor.close()
                }

                try {
                    val logitsTensor = result.get("logits").orElseThrow {
                        IllegalStateException("Выход logits отсутствует")
                    } as OnnxTensor

                    val logits = logitsTensor.floatBuffer
                    val offset = (sequenceLength - 1) * VOCAB_SIZE

                    require(logits.remaining() >= offset + VOCAB_SIZE) {
                        "Неожиданный размер выхода logits"
                    }

                    val adjustedLogits = FloatArray(VOCAB_SIZE) {
    logits.get(offset + it)
}

// Repetition Penalty
for (tokenId in generated.toSet()) {
    if (tokenId in adjustedLogits.indices) {
        val value = adjustedLogits[tokenId]

        adjustedLogits[tokenId] =
            if (value > 0f) {
                value / REPETITION_PENALTY
            } else {
                value * REPETITION_PENALTY
            }
    }
}

// No-repeat 3-gram
if (generated.size >= NO_REPEAT_NGRAM_SIZE - 1) {
    val prefix = generated
        .takeLast(NO_REPEAT_NGRAM_SIZE - 1)

    for (i in 0 until generated.size - NO_REPEAT_NGRAM_SIZE + 1) {
        val previousPrefix = generated.subList(
            i,
            i + NO_REPEAT_NGRAM_SIZE - 1
        )

        if (previousPrefix == prefix) {
            val blockedToken = generated[
                i + NO_REPEAT_NGRAM_SIZE - 1
            ]

            if (blockedToken in adjustedLogits.indices) {
                adjustedLogits[blockedToken] = Float.NEGATIVE_INFINITY
            }
        }
    }
}

// Greedy Decoding
var bestId = 0
var bestValue = Float.NEGATIVE_INFINITY

for (i in 0 until VOCAB_SIZE) {
    val value = adjustedLogits[i]

    if (value > bestValue) {
        bestValue = value
        bestId = i
    }
}

                    if (bestId in EOS_IDS) {
                        return tokenizer.decode(generated.toIntArray())
                    }

                    generated.add(bestId)
                    onToken(bestId)

                    // Копируем новый KV-кэш до закрытия результатов.
                    val newPast = LinkedHashMap<String, OnnxTensor>()

                    try {
                        for (layer in 0 until LAYERS) {
                            for (kind in listOf("key", "value")) {
                                val outputName = "present.$layer.$kind"
                                val inputName = "past_key_values.$layer.$kind"

                                val output = result.get(outputName).orElseThrow {
                                    IllegalStateException(
                                        "Отсутствует выход $outputName"
                                    )
                                } as OnnxTensor

                                newPast[inputName] = copyFloatTensor(output)
                            }
                        }
                    } catch (e: Exception) {
                        newPast.values.forEach { it.close() }
                        throw e
                    }

                    past.values.forEach { it.close() }
                    past.clear()
                    past.putAll(newPast)

                    pastLength += sequenceLength
                    currentIds = longArrayOf(bestId.toLong())
                } finally {
                    result.close()
                }
            }

            return tokenizer.decode(generated.toIntArray())
        } finally {
            past.values.forEach {
                try {
                    it.close()
                } catch (_: Exception) {
                }
            }
        }
    }

    private fun longTensor(
        values: LongArray,
        shape: LongArray
    ): OnnxTensor {
        return OnnxTensor.createTensor(
            env,
            LongBuffer.wrap(values),
            shape
        )
    }

    private fun copyFloatTensor(source: OnnxTensor): OnnxTensor {
        val shape = source.info.shape
        val sourceBuffer = source.floatBuffer
        val data = FloatArray(sourceBuffer.remaining())

        sourceBuffer.get(data)

        return OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(data),
            shape
        )
    }

    override fun close() {
        session.close()
        options.close()
    }
}