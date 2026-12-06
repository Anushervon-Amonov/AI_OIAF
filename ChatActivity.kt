package com.anushervon.aioiaf

import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.*
import androidx.appcompat.app.AppCompatActivity
import java.util.concurrent.Executors

class ChatActivity : AppCompatActivity() {

    private lateinit var localAI: LocalAI
    private lateinit var messagesLayout: LinearLayout
    private lateinit var scrollView: ScrollView
    private lateinit var input: EditText
    private lateinit var sendButton: Button
    private lateinit var statusText: TextView

    private val executor = Executors.newSingleThreadExecutor()
    private val history = StringBuilder()
    private var isGenerating = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        localAI = LocalAI(this)

        createInterface()

        addMessage(
            "Здравствуйте! Я AI_OIAF — офлайн-помощник фермера. " +
            "Задайте вопрос о растениях, болезнях или сельском хозяйстве.",
            false
        )
    }

    private fun createInterface() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.rgb(245, 247, 245))
        }

        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(16, 12, 16, 12)
            setBackgroundColor(Color.rgb(30, 110, 65))
        }

        val backButton = TextView(this).apply {
            text = "‹"
            textSize = 36f
            setTextColor(Color.WHITE)
            setPadding(0, 0, 20, 0)
            setOnClickListener { finish() }
        }

        val title = TextView(this).apply {
            text = "AI_OIAF Chat"
            textSize = 21f
            setTypeface(null, Typeface.BOLD)
            setTextColor(Color.WHITE)
        }

        header.addView(backButton)
        header.addView(title)

        scrollView = ScrollView(this).apply {
            isFillViewport = true
            setPadding(12, 12, 12, 12)
        }

        messagesLayout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }

        scrollView.addView(messagesLayout)

        statusText = TextView(this).apply {
            text = "● Offline"
            textSize = 12f
            setTextColor(Color.rgb(40, 130, 70))
            setPadding(16, 5, 16, 5)
        }

        val bottom = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(10, 8, 10, 8)
            setBackgroundColor(Color.WHITE)
        }

        input = EditText(this).apply {
            hint = "Напишите сообщение..."
            textSize = 16f
            maxLines = 4
            minLines = 1
            setPadding(14, 10, 14, 10)
            imeOptions = EditorInfo.IME_ACTION_SEND
            setSingleLine(false)
        }

        sendButton = Button(this).apply {
            text = "➤"
            textSize = 20f
            setTextColor(Color.WHITE)
            backgroundTintList =
                android.content.res.ColorStateList.valueOf(
                    Color.rgb(30, 130, 75)
                )
        }

        bottom.addView(
            input,
            LinearLayout.LayoutParams(0, -2, 1f)
        )

        bottom.addView(
            sendButton,
            LinearLayout.LayoutParams(-2, -2)
        )

        root.addView(header)
        root.addView(
            scrollView,
            LinearLayout.LayoutParams(-1, 0, 1f)
        )
        root.addView(statusText)
        root.addView(bottom)

        setContentView(root)

        sendButton.setOnClickListener {
            sendMessage()
        }

        input.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_SEND) {
                sendMessage()
                true
            } else {
                false
            }
        }
    }

    private fun addMessage(message: String, isUser: Boolean) {
        val bubble = TextView(this).apply {
            text = message
            textSize = 16f
            setTextColor(
                if (isUser) Color.WHITE else Color.rgb(35, 45, 38)
            )
            setPadding(15, 12, 15, 12)

            background = GradientDrawable().apply {
                cornerRadius = 22f
                setColor(
                    if (isUser) Color.rgb(40, 130, 80)
                    else Color.WHITE
                )
            }
        }

        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = if (isUser) Gravity.END else Gravity.START
            setPadding(4, 5, 4, 5)
        }

        row.addView(
            bubble,
            LinearLayout.LayoutParams(
                (resources.displayMetrics.widthPixels * 0.78f).toInt(),
                -2
            )
        )

        messagesLayout.addView(row)

        scrollView.post {
            scrollView.fullScroll(View.FOCUS_DOWN)
        }
    }

    private fun sendMessage() {
        if (isGenerating) return

        val question = input.text.toString().trim()

        if (question.isEmpty()) {
            input.error = "Введите вопрос"
            return
        }

        if (!localAI.isReady()) {
            Toast.makeText(
                this,
                localAI.getStatus(),
                Toast.LENGTH_LONG
            ).show()
            return
        }

        input.text.clear()

        addMessage(question, true)

        history.append("Пользователь: ")
            .append(question)
            .append("\n")

        isGenerating = true
        sendButton.isEnabled = false
        input.isEnabled = false
        statusText.text = "● Qwen формирует ответ..."

        val loading = TextView(this).apply {
            text = "AI_OIAF печатает..."
            textSize = 14f
            setTextColor(Color.GRAY)
            setPadding(12, 8, 12, 8)
            tag = "loading"
        }

        messagesLayout.addView(loading)

        scrollView.post {
            scrollView.fullScroll(View.FOCUS_DOWN)
        }

        val prompt = history.toString()

        executor.execute {
            var answer = ""
            var error: String? = null

            try {
                answer = localAI.generateResponse(prompt)

                if (answer.isBlank()) {
                    answer = "Не удалось сформировать ответ."
                }
            } catch (e: Exception) {
                error = "${e.javaClass.simpleName}: ${e.message}"
            }

            runOnUiThread {
                messagesLayout.removeView(loading)

                isGenerating = false
                sendButton.isEnabled = true
                input.isEnabled = true
                statusText.text = "● Offline"

                if (isFinishing || isDestroyed) return@runOnUiThread

                if (error != null) {
                    addMessage("Ошибка Qwen: $error", false)
                } else {
                    addMessage(answer, false)

                    history.append("AI_OIAF: ")
                        .append(answer)
                        .append("\n")
                }
            }
        }
    }

    override fun onDestroy() {
        executor.shutdownNow()
        super.onDestroy()
    }
}