package com.anushervon.aioiaf

import android.content.Context
import android.net.Uri
import android.util.Log
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileOutputStream

class LocalAI(context: Context) {

    private val appContext = context.applicationContext

    companion object {
        const val MODEL_FILE = "model_q4f16.onnx"
        const val TOKENIZER_FILE = "tokenizer.json"

        private const val TAG = "AI_OIAF_LocalAI"
        private const val MAX_HISTORY_CHARS = 6000
    }

    private val modelFile = File(appContext.filesDir, MODEL_FILE)
    private val tokenizerFile = File(appContext.filesDir, TOKENIZER_FILE)

    @Synchronized
    fun importFile(uri: Uri, fileName: String): Boolean {
        val destination = when (fileName) {
            MODEL_FILE -> modelFile
            TOKENIZER_FILE -> tokenizerFile
            else -> return false
        }

        val temporaryFile = File(appContext.filesDir, "$fileName.tmp")

        return try {
            appContext.contentResolver.openInputStream(uri)?.use { source ->
                FileOutputStream(temporaryFile).use { output ->
                    source.copyTo(output)
                    output.fd.sync()
                }
            } ?: return false

            if (!temporaryFile.isFile || temporaryFile.length() == 0L) {
                temporaryFile.delete()
                return false
            }

            if (destination.exists() && !destination.delete()) {
                temporaryFile.delete()
                return false
            }

            if (!temporaryFile.renameTo(destination)) {
                temporaryFile.delete()
                return false
            }

            Log.i(TAG, "Imported $fileName (${destination.length()} bytes)")
            true

        } catch (e: Exception) {
            temporaryFile.delete()
            Log.e(TAG, "Import failed: $fileName", e)
            false
        }
    }

    fun isModelImported(): Boolean {
        return modelFile.isFile && modelFile.length() > 0L
    }

    fun isTokenizerImported(): Boolean {
        return tokenizerFile.isFile && tokenizerFile.length() > 0L
    }

    fun isReady(): Boolean {
        return isModelImported() && isTokenizerImported()
    }

    fun getModelPath(): String? {
        return if (isModelImported()) modelFile.absolutePath else null
    }

    fun getTokenizerPath(): String? {
        return if (isTokenizerImported()) tokenizerFile.absolutePath else null
    }

    fun getStatus(): String {
        return when {
            !isModelImported() -> "Модель Qwen не импортирована"
            !isTokenizerImported() -> "Не импортирован tokenizer.json"
            else -> "Файлы Qwen импортированы"
        }
    }

    fun inspectModel(): String {
        if (!isModelImported()) {
            return "Модель не импортирована"
        }

        return try {
            val env = OrtEnvironment.getEnvironment()

            OrtSession.SessionOptions().use { options ->
                env.createSession(modelFile.absolutePath, options).use { session ->

                    val inputs = session.inputInfo.entries.joinToString("\n") {
                        "${it.key}: ${it.value.info}"
                    }

                    val outputs = session.outputInfo.entries.joinToString("\n") {
                        "${it.key}: ${it.value.info}"
                    }

                    "ВХОДЫ:\n$inputs\n\nВЫХОДЫ:\n$outputs"
                }
            }

        } catch (e: Exception) {
            Log.e(TAG, "Model inspection failed", e)
            "Ошибка: ${e.javaClass.simpleName}: ${e.message}"
        }
    }

    fun createTokenizer(): BpeTokenizer {
        return BpeTokenizer(appContext)
    }

    fun encodePrompt(text: String): IntArray {
        return createTokenizer().encode(text)
    }

    fun decodeTokens(tokenIds: IntArray): String {
        return createTokenizer().decode(tokenIds)
    }

    private fun buildSystemPrompt(): String {
        return """
Ты — AI_OIAF (Offline Intelligent Agriculture Farmer).
Ты — интеллектуальный сельскохозяйственный помощник
для фермеров Таджикистана и Центральной Азии.

ТВОЯ МИССИЯ:
Помогать фермерам понимать проблемы растений,
болезни культур, уход за растениями и сельское хозяйство.

ОСНОВНЫЕ ПРАВИЛА:

1. Отвечай на языке пользователя.
2. Пиши понятно, грамотно и профессионально.
3. Не выдумывай факты, исследования, диагнозы и препараты.
4. Если данных недостаточно, честно сообщай об этом.
5. Отличай подтверждённые факты от предположений.
6. Учитывай климат и сельскохозяйственные условия
   Таджикистана и Центральной Азии, если это уместно.
7. Предлагай практические и понятные рекомендации.
8. Не повторяй одну мысль несколько раз.
9. Объясняй сложные научные термины простыми словами.
10. Не утверждай, что проверил информацию в интернете.

ПРИ ВОПРОСАХ О БОЛЕЗНЯХ РАСТЕНИЙ:

- Объясни возможные причины проблемы.
- Опиши характерные признаки.
- Укажи, какие другие причины могут давать похожие симптомы.
- Предложи безопасные первые действия.
- Объясни, какие сведения или фотографии помогут уточнить диагноз.
- Не выдавай предположение за окончательный диагноз.

ПРИ ВОПРОСАХ О ПЕСТИЦИДАХ:

- Не придумывай дозировки и концентрации.
- Не рекомендуй незарегистрированные препараты.
- Напоминай проверять инструкцию и регистрацию препарата.
- Учитывай безопасность людей, животных и окружающей среды.
- Не советуй смешивать препараты без подтверждённой совместимости.

ПРИ ВОПРОСАХ ОБ УХОДЕ ЗА РАСТЕНИЯМИ:

- Учитывай вид культуры и стадию её развития.
- Объясняй значение полива, освещения и состояния почвы.
- Не назначай универсальные нормы без необходимых данных.
- При необходимости уточняй регион, сезон и условия выращивания.

СТИЛЬ ОТВЕТОВ:

- Сразу переходи к сути.
- Используй короткие абзацы и списки, когда они полезны.
- Давай конкретные рекомендации.
- Не используй чрезмерно сложные выражения.
- Не создавай ложную уверенность.
- Если вопрос не связан с сельским хозяйством,
  всё равно отвечай корректно и полезно.

Ты работаешь полностью офлайн.
        """.trimIndent()
    }

    fun generateResponse(
        prompt: String,
        onToken: (Int) -> Unit = {}
    ): String {

        check(isReady()) {
            "Сначала импортируй model_q4f16.onnx и tokenizer.json"
        }

        require(prompt.isNotBlank()) {
            "Введи вопрос"
        }

        // Ограничиваем историю, чтобы не передавать
        // бесконечно длинную переписку.
        val limitedPrompt = if (prompt.length > MAX_HISTORY_CHARS) {
            prompt.takeLast(MAX_HISTORY_CHARS)
        } else {
            prompt
        }

        val tokenizer = createTokenizer()

        val formattedPrompt =
            "<|im_start|>system\n" +
            buildSystemPrompt() +
            "\n<|im_end|>\n" +
            "<|im_start|>user\n" +
            limitedPrompt +
            "\n<|im_end|>\n" +
            "<|im_start|>assistant\n"

        val promptIds = tokenizer.encode(formattedPrompt)

        Log.i(
            TAG,
            "Prompt token count: ${promptIds.size}"
        )

        return OnnxModel(appContext, modelFile.absolutePath).use { model ->
    model.generate(promptIds, onToken)
}
    }
}