package com.anushervon.aioiaf

import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.speech.RecognizerIntent
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.exifinterface.media.ExifInterface
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.exp
import org.json.JSONObject

class MainActivity : AppCompatActivity() {

    companion object {
        private const val MODEL_NAME = "ai_oiaf_mobilenetv3_pv25.onnx"
        private const val MODEL_DATA_NAME = "ai_oiaf_mobilenetv3_pv25.onnx.data"
        private const val SPECIES_MODEL_NAME = "ai_oiaf_species_effb0.onnx"
private const val SPECIES_CLASSES_NAME = "species_classes.json"
        private const val PLANT_FILTER_MODEL_NAME = "ai_oiaf_plant_filter_mobilenetv3_small.onnx"
        private const val PLANT_FILTER_DATA_NAME = "ai_oiaf_plant_filter_mobilenetv3_small.onnx.data"

        private const val PLANT_FILTER_MIN_CONFIDENCE = 0.50f
        private const val IMAGE_SIZE = 224
        private const val REQUEST_IMAGE = 1001
        private const val REQUEST_VOICE = 1002
        private const val MIN_CONFIDENCE = 0.55f
private const val MIN_CONFIDENCE_MARGIN = 0.15f
        private const val PREFS_NAME = "ai_oiaf_preferences"
        private const val HISTORY_KEY = "analysis_history"
        private const val FEEDBACK_KEY = "analysis_feedback"

        private const val BG_COLOR = "#07140D"
        private const val CARD_COLOR = "#10251A"
        private const val CARD_COLOR_2 = "#153522"
        private const val GREEN = "#4CAF50"
        private const val GREEN_LIGHT = "#81C784"
        private const val TEXT_PRIMARY = "#F2F7F3"
        private const val TEXT_SECONDARY = "#AFC1B4"
        private const val RED = "#EF5350"
        private const val ORANGE = "#FFB74D"
    }

    
private var ortEnvironment: OrtEnvironment? = null
private var currentSession: OrtSession? = null
private var speciesSession: OrtSession? = null
private var plantFilterSession: OrtSession? = null

private var speciesClasses: Array<String> = emptyArray()
private var plantFilterReady = false

private var selectedBitmap: Bitmap? = null
private var modelReady = false
private var modelLoading = false
private var analysisRunning = false
private var currentLanguage = "ru"

    private lateinit var localAI: LocalAI
    private lateinit var rootLayout: LinearLayout
    private lateinit var contentLayout: LinearLayout
    private lateinit var imageView: ImageView
    private lateinit var imageStatusText: TextView
    private lateinit var analyzeButton: Button
    private lateinit var selectPhotoButton: Button
    private lateinit var resultText: TextView
    private lateinit var recommendationText: TextView
    private lateinit var modelStatusText: TextView

    private val requestQwenModel =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            uri?.let {
                val success = localAI.importFile(it, LocalAI.MODEL_FILE)
                Toast.makeText(
                    this,
                    if (success) "Модель Qwen импортирована"
                    else "Ошибка импорта модели",
                    Toast.LENGTH_LONG
                ).show()
                refreshHomeIfVisible()
            }
        }

    private val requestQwenTokenizer =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            uri?.let {
                val success = localAI.importFile(it, LocalAI.TOKENIZER_FILE)
                Toast.makeText(
                    this,
                    if (success) "Токенизатор импортирован"
                    else "Ошибка импорта токенизатора",
                    Toast.LENGTH_LONG
                ).show()
                refreshHomeIfVisible()
            }
        }

    private val classNames = arrayOf(
        "Apple___Apple_scab",
        "Apple___Black_rot",
        "Apple___Cedar_apple_rust",
        "Apple___healthy",
        "Bell_pepper_leaf_spot",
        "Blueberry_leaf",
        "Corn_leaf_blight",
        "Corn_rust_leaf",
        "Grape___Black_rot",
        "Grape___Esca_(Black_Measles)",
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
        "Grape___healthy",
        "Potato_early_blight",
        "Potato_late_blight",
        "Squash_powdery_mildew",
        "Tomato___Bacterial_spot",
        "Tomato___Early_blight",
        "Tomato___Late_blight",
        "Tomato___Leaf_Mold",
        "Tomato___Septoria_leaf_spot",
        "Tomato___Spider_mites_Two-spotted_spider_mite",
        "Tomato___Target_Spot",
        "Tomato___healthy",
        "Tomato_mosaic_virus",
        "Tomato_yellow_leaf_virus"
    )

    data class AnalysisRecord(
        val diagnosis: String,
        val confidence: Float,
        val timestamp: Long
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        localAI = LocalAI(this)

        window.statusBarColor = Color.parseColor(BG_COLOR)
        window.navigationBarColor = Color.parseColor(BG_COLOR)

        createInterface()
        initializeModel()
    }

    override fun onDestroy() {
    try {
        currentSession?.close()
    } catch (_: Exception) {
    }
    currentSession = null

    try {
        speciesSession?.close()
    } catch (_: Exception) {
    }
    speciesSession = null

    try {
        plantFilterSession?.close()
    } catch (_: Exception) {
    }
    plantFilterSession = null

    try {
        ortEnvironment?.close()
    } catch (_: Exception) {
    }
    ortEnvironment = null

    selectedBitmap?.let {
        try {
            it.recycle()
        } catch (_: Exception) {
        }
    }
    selectedBitmap = null

    super.onDestroy()
}

    private fun refreshHomeIfVisible() {
        if (::contentLayout.isInitialized && contentLayout.childCount > 0) {
            showHome()
        }
    }

    private fun createInterface() {
        rootLayout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.parseColor(BG_COLOR))
        }

        rootLayout.addView(createHeader())

        val scrollView = ScrollView(this).apply {
            isFillViewport = true
        }

        contentLayout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(12), dp(16), dp(24))
        }

        scrollView.addView(contentLayout)

        rootLayout.addView(
            scrollView,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1f
            )
        )

        rootLayout.addView(createBottomNavigation())
        setContentView(rootLayout)
        showHome()
    }

    private fun createHeader(): LinearLayout {
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(14), dp(16), dp(14))
            setBackgroundColor(Color.parseColor("#0A1C12"))
        }

        val titleContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }

        val title = TextView(this).apply {
            text = "AI_OIAF"
            textSize = 22f
            setTextColor(Color.WHITE)
            setTypeface(null, android.graphics.Typeface.BOLD)
        }

        val subtitle = TextView(this).apply {
            text = "Offline Intelligent Agriculture Farmer"
            textSize = 11f
            setTextColor(Color.parseColor(TEXT_SECONDARY))
        }

        titleContainer.addView(title)
        titleContainer.addView(subtitle)

        header.addView(
            titleContainer,
            LinearLayout.LayoutParams(
                0,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                1f
            )
        )

        val badge = TextView(this).apply {
            text = "● Offline"
            textSize = 12f
            setTextColor(Color.parseColor(GREEN_LIGHT))
            setPadding(dp(10), dp(6), dp(10), dp(6))
            setBackgroundColor(Color.parseColor("#163A24"))
        }

        header.addView(badge)
        return header
    }

    private fun createBottomNavigation(): LinearLayout {
        val navigation = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
            setPadding(dp(6), dp(6), dp(6), dp(6))
            setBackgroundColor(Color.parseColor("#0A1C12"))
        }

        val home = createNavigationButton("⌂\nГлавная")
        val analyses = createNavigationButton("▣\nАнализы")
        val more = createNavigationButton("⋮\nЕщё")

        home.setOnClickListener { showHome() }
        analyses.setOnClickListener { showAnalyses() }
        more.setOnClickListener { showMore() }

        navigation.addView(home, LinearLayout.LayoutParams(0, dp(58), 1f))
        navigation.addView(analyses, LinearLayout.LayoutParams(0, dp(58), 1f))
        navigation.addView(more, LinearLayout.LayoutParams(0, dp(58), 1f))

        return navigation
    }

    private fun createNavigationButton(text: String): Button {
        return Button(this).apply {
            this.text = text
            textSize = 12f
            setTextColor(Color.parseColor(TEXT_SECONDARY))
            setBackgroundColor(Color.TRANSPARENT)
            isAllCaps = false
        }
    }

    private fun showHome() {
        contentLayout.removeAllViews()
        contentLayout.addView(createQwenImportSection())

        addTitle(
            "Помощник фермера",
            "Анализируйте растение без интернета"
        )

        val modelCard = createCard()

        modelStatusText = TextView(this).apply {
            text = when {
                modelReady -> "✓ AI готов • Offline • 25 классов + 13 видов"
                modelLoading -> "⏳ AI-модель загружается..."
                else -> "⚠ AI-модель ещё не готова"
            }
            textSize = 13f
            setTextColor(
                Color.parseColor(
                    if (modelReady) GREEN_LIGHT else ORANGE
                )
            )
        }

        modelCard.addView(modelStatusText)
        contentLayout.addView(modelCard)

        val photoCard = createCard()

        imageView = ImageView(this).apply {
            setBackgroundColor(Color.parseColor("#0B1D13"))
            scaleType = ImageView.ScaleType.CENTER_INSIDE
            setImageResource(android.R.drawable.ic_menu_gallery)
        }

        photoCard.addView(
            imageView,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(220)
            )
        )

        imageStatusText = TextView(this).apply {
            text = if (selectedBitmap == null) {
                "Добавьте фото растения"
            } else {
                "✓ Фото выбрано"
            }
            textSize = 15f
            gravity = Gravity.CENTER
            setTextColor(
                Color.parseColor(
                    if (selectedBitmap == null) TEXT_PRIMARY else GREEN_LIGHT
                )
            )
            setPadding(dp(8), dp(12), dp(8), dp(12))
        }

        photoCard.addView(imageStatusText)

        selectPhotoButton = createPrimaryButton("📷  Выбрать фото")
        selectPhotoButton.setOnClickListener { openImagePicker() }
        photoCard.addView(selectPhotoButton, matchParams())

        contentLayout.addView(photoCard)

        selectedBitmap?.let {
            imageView.setImageBitmap(it)
        }

        analyzeButton = createPrimaryButton("🔬  Анализировать растение")
        analyzeButton.isEnabled = false
        analyzeButton.setOnClickListener { analyzeImage() }
        contentLayout.addView(analyzeButton, matchParams())

        resultText = createResultText()
        recommendationText = createResultText()

        val resultCard = createCard()

        val resultTitle = TextView(this).apply {
            text = "Результат анализа"
            textSize = 18f
            setTextColor(Color.WHITE)
            setTypeface(null, android.graphics.Typeface.BOLD)
        }

        resultCard.addView(resultTitle)
        resultCard.addView(resultText)
        resultCard.addView(recommendationText)
        contentLayout.addView(resultCard)

        val feedbackButton = createSecondaryButton("💬  Оставить отзыв")
        feedbackButton.setOnClickListener { showFeedbackDialog() }
        contentLayout.addView(feedbackButton, matchParams())

        addSectionTitle("AI-помощник")

        val assistantCard = createCard()

        addFeatureButton(
            assistantCard,
            "🎙  Voice AI",
            "Голосовой ввод вопросов"
        ) {
            startVoiceRecognition()
        }

        addFeatureButton(
    assistantCard,
    "💬  Chat",
    "Задать вопрос помощнику"
) {
    startActivity(
        android.content.Intent(this, ChatActivity::class.java)
    )
}

        addFeatureButton(
            assistantCard,
            "🧠  AI Learning",
            "Локальное сохранение отзывов"
        ) {
            showLearningInfo()
        }

        addFeatureButton(
            assistantCard,
            "☁  Smart Sync",
            "Информация о синхронизации"
        ) {
            showSmartSyncInfo()
        }

        contentLayout.addView(assistantCard)

        addSectionTitle("Безопасность")

        val emergency = createSecondaryButton("⚠  Emergency Mode")
        emergency.setOnClickListener { showEmergencyDialog() }
        contentLayout.addView(emergency, matchParams())

        addFooter()
        updateAnalyzeButton()
    }

    private fun updateAnalyzeButton() {
        if (!::analyzeButton.isInitialized) return

        val ready = modelReady &&
            selectedBitmap != null &&
            !modelLoading &&
            !analysisRunning

        analyzeButton.isEnabled = ready
        analyzeButton.alpha = if (ready) 1.0f else 0.55f
    }

    
private fun initializeModel() {
    if (modelLoading) return

    modelLoading = true
    modelReady = false
    plantFilterReady = false
    updateAnalyzeButton()

    if (::modelStatusText.isInitialized) {
        modelStatusText.text = "⏳ AI-модели загружаются..."
        modelStatusText.setTextColor(Color.parseColor(ORANGE))
    }

    Thread {
        var newMainSession: OrtSession? = null
        var newFilterSession: OrtSession? = null
        var newSpeciesSession: OrtSession? = null

        try {
            // 1. Загрузка основной PV25-модели
            val onnxFile = copyAssetToInternalStorage(MODEL_NAME)

            if (!onnxFile.exists() || onnxFile.length() == 0L) {
                throw IllegalStateException("PV25 ONNX-файл отсутствует или пуст.")
            }

            if (assetExists(MODEL_DATA_NAME)) {
                val dataFile = copyAssetToInternalStorage(MODEL_DATA_NAME)

                if (!dataFile.exists() || dataFile.length() == 0L) {
                    throw IllegalStateException(
                        "Не удалось скопировать PV25 external data."
                    )
                }
            }

            val environment = OrtEnvironment.getEnvironment()

            val options = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
                setInterOpNumThreads(1)
            }

            newMainSession = environment.createSession(
                onnxFile.absolutePath,
                options
            )

            // 2. Загрузка Species EfficientNet-B0
            val speciesFile = copyAssetToInternalStorage(
                SPECIES_MODEL_NAME
            )

            if (!speciesFile.exists() || speciesFile.length() == 0L) {
                throw IllegalStateException(
                    "Species EfficientNet-B0 ONNX-файл отсутствует или пуст."
                )
            }

            val speciesJson = assets.open(SPECIES_CLASSES_NAME)
                .bufferedReader()
                .use { it.readText() }

            val jsonObject = org.json.JSONObject(speciesJson)
            val jsonArray = jsonObject.getJSONArray("classes")

            val loadedSpeciesClasses = Array(jsonArray.length()) {
                jsonArray.getString(it)
            }

            if (loadedSpeciesClasses.size != 13) {
                throw IllegalStateException(
                    "Ожидалось 13 классов Species, найдено: ${loadedSpeciesClasses.size}"
                )
            }

            newSpeciesSession = environment.createSession(
                speciesFile.absolutePath,
                options
            )

            // 3. Загрузка Plant Filter
            var filterLoaded = false

            if (assetExists(PLANT_FILTER_MODEL_NAME)) {
                try {
                    val filterFile = copyAssetToInternalStorage(
                        PLANT_FILTER_MODEL_NAME
                    )

                    if (!filterFile.exists() || filterFile.length() == 0L) {
                        throw IllegalStateException(
                            "Plant Filter ONNX-файл пуст."
                        )
                    }

                    if (assetExists(PLANT_FILTER_DATA_NAME)) {
                        val filterDataFile = copyAssetToInternalStorage(
                            PLANT_FILTER_DATA_NAME
                        )

                        if (!filterDataFile.exists() ||
                            filterDataFile.length() == 0L
                        ) {
                            throw IllegalStateException(
                                "Plant Filter external data пуст."
                            )
                        }
                    }

                    newFilterSession = environment.createSession(
                        filterFile.absolutePath,
                        options
                    )

                    filterLoaded = true

                } catch (_: Exception) {
                    try {
                        newFilterSession?.close()
                    } catch (_: Exception) {
                    }

                    newFilterSession = null
                    filterLoaded = false
                }
            }

            // 4. Сохранение загруженных моделей
            ortEnvironment = environment

            currentSession = newMainSession
            speciesSession = newSpeciesSession
            speciesClasses = loadedSpeciesClasses

            plantFilterSession = newFilterSession
            plantFilterReady = filterLoaded

            modelReady = true
            modelLoading = false

            runOnUiThread {
                if (!isFinishing && !isDestroyed) {
                    val filterStatus =
                        if (plantFilterReady) " + Plant Filter" else ""

                    modelStatusText.text =
                        "✓ AI готов • Offline • 25 классов + Species$filterStatus"

                    modelStatusText.setTextColor(
                        Color.parseColor(GREEN_LIGHT)
                    )

                    updateAnalyzeButton()
                }
            }

        } catch (e: Exception) {

            try {
                newMainSession?.close()
            } catch (_: Exception) {
            }

            try {
                newFilterSession?.close()
            } catch (_: Exception) {
            }

            try {
                newSpeciesSession?.close()
            } catch (_: Exception) {
            }

            modelReady = false
            modelLoading = false
            plantFilterReady = false

            runOnUiThread {
                if (!isFinishing && !isDestroyed) {
                    modelStatusText.text =
                        "⚠ Ошибка загрузки моделей\n${e.message ?: "Неизвестная ошибка"}"

                    modelStatusText.setTextColor(
                        Color.parseColor(RED)
                    )

                    updateAnalyzeButton()

                    Toast.makeText(
                        this,
                        "Ошибка загрузки ONNX-моделей",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }
        }
    }.start()
}


    private fun assetExists(name: String): Boolean {
        return try {
            assets.open(name).use { }
            true
        } catch (_: Exception) {
            false
        }
    }

    private fun copyAssetToInternalStorage(assetName: String): File {
        val destination = File(filesDir, assetName)

        if (destination.exists() && destination.length() > 0L) {
            return destination
        }

        val temporary = File(filesDir, "$assetName.tmp")

        try {
            assets.open(assetName).use { input ->
                FileOutputStream(temporary).use { output ->
                    val buffer = ByteArray(64 * 1024)

                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        output.write(buffer, 0, count)
                    }

                    output.flush()
                }
            }

            if (temporary.length() <= 0L) {
                throw IllegalStateException("Скопированный файл пуст: $assetName")
            }

            if (destination.exists() && !destination.delete()) {
                throw IllegalStateException("Не удалось обновить файл: $assetName")
            }

            if (!temporary.renameTo(destination)) {
                temporary.copyTo(destination, overwrite = true)
                temporary.delete()
            }

            return destination
        } catch (e: Exception) {
            temporary.delete()
            throw e
        }
    }

    private fun openImagePicker() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            type = "image/*"
            addCategory(Intent.CATEGORY_OPENABLE)
        }

        try {
            startActivityForResult(intent, REQUEST_IMAGE)
        } catch (_: Exception) {
            val fallback = Intent(Intent.ACTION_GET_CONTENT).apply {
                type = "image/*"
            }
            startActivityForResult(fallback, REQUEST_IMAGE)
        }
    }

    @Deprecated("Deprecated in Android API")
    override fun onActivityResult(
        requestCode: Int,
        resultCode: Int,
        data: Intent?
    ) {
        super.onActivityResult(requestCode, resultCode, data)

        if (resultCode != RESULT_OK) return

        when (requestCode) {
            REQUEST_IMAGE -> {
                val uri = data?.data ?: return

                try {
                val bitmap = loadBitmap(uri)
    
                    

                    selectedBitmap?.let {
                        if (it !== bitmap && !it.isRecycled) {
                            it.recycle()
                        }
                    }

                    selectedBitmap = bitmap

                    if (::imageView.isInitialized) {
                        imageView.setImageBitmap(bitmap)
                    }

                    if (::imageStatusText.isInitialized) {
                        imageStatusText.text = "✓ Фото выбрано"
                        imageStatusText.setTextColor(Color.parseColor(GREEN_LIGHT))
                    }

                    if (::resultText.isInitialized) resultText.text = ""
                    if (::recommendationText.isInitialized) {
                        recommendationText.text = ""
                    }

                    updateAnalyzeButton()

                    if (!modelReady) {
                        Toast.makeText(
                            this,
                            "Фото выбрано. Ожидается загрузка AI-модели.",
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                } catch (_: Exception) {
                    Toast.makeText(
                        this,
                        "Не удалось открыть изображение.",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }

            REQUEST_VOICE -> {
                val results = data?.getStringArrayListExtra(
                    RecognizerIntent.EXTRA_RESULTS
                )

                val spokenText = results?.firstOrNull()

                if (!spokenText.isNullOrBlank()) {
                    showVoiceResult(spokenText)
                }
            }
        }
    }

    

    private fun analyzeImage() {
    if (!modelReady) {
        Toast.makeText(this, "AI-модели ещё не готовы.", Toast.LENGTH_SHORT).show()
        return
    }

    val bitmap = selectedBitmap
    if (bitmap == null || bitmap.isRecycled) {
        Toast.makeText(this, "Сначала выберите фото.", Toast.LENGTH_SHORT).show()
        return
    }

    val main = currentSession
    val species = speciesSession
    val filter = plantFilterSession
    val environment = ortEnvironment
    val classes = speciesClasses.copyOf()

    if (main == null || species == null || environment == null || classes.size != 13) {
        Toast.makeText(this, "Не все AI-модели загружены.", Toast.LENGTH_LONG).show()
        return
    }

    analysisRunning = true
    updateAnalyzeButton()
    selectPhotoButton.isEnabled = false

    resultText.text = "⏳ Определяем растение..."
    resultText.setTextColor(Color.parseColor(TEXT_SECONDARY))
    recommendationText.text = ""

    Thread {
        try {
            val inputData = preprocessImage(bitmap)

            // 1. Plant Filter
            if (plantFilterReady && filter != null) {
                val filterOutput = runOnnxModel(filter, inputData, environment)
                val filterProbabilities = softmax(filterOutput)

                val plantConfidence = when {
                    filterProbabilities.size > 1 -> filterProbabilities[1]
                    filterProbabilities.size == 1 -> filterProbabilities[0]
                    else -> 0f
                }

                if (plantConfidence < PLANT_FILTER_MIN_CONFIDENCE) {
                    runOnUiThread {
                        if (!isFinishing && !isDestroyed) {
                            resultText.text =
                                "⚠ Растение не обнаружено\n" +
                                "Уверенность фильтра: ${(plantConfidence * 100).toInt()}%"
                            resultText.setTextColor(Color.parseColor(RED))
                            recommendationText.text =
                                "Загрузите чёткое фото растения."
                        }
                    }
                    return@Thread
                }
            }

            // 2. Species EfficientNet-B0
            val speciesOutput = runOnnxModel(species, inputData, environment)

            if (speciesOutput.size != classes.size) {
                throw IllegalStateException(
                    "Species: ожидалось ${classes.size} выходов, получено ${speciesOutput.size}."
                )
            }

            val speciesProbabilities = softmax(speciesOutput)
            val speciesSorted = speciesProbabilities.indices.sortedByDescending {
                speciesProbabilities[it]
            }

            val speciesIndex = speciesSorted[0]
            val speciesConfidence = speciesProbabilities[speciesIndex]
            val speciesMargin =
                speciesConfidence - speciesProbabilities[speciesSorted[1]]

            val speciesName = classes[speciesIndex]
            val plantName = speciesDisplayName(speciesName)

            if (
                speciesConfidence < MIN_CONFIDENCE ||
                speciesMargin < MIN_CONFIDENCE_MARGIN
            ) {
                runOnUiThread {
                    if (!isFinishing && !isDestroyed) {
                        resultText.text =
                            "⚠ Вид растения определён неуверенно\n\n" +
                            "Предположение: $plantName\n" +
                            "Уверенность: ${(speciesConfidence * 100).toInt()}%"

                        resultText.setTextColor(Color.parseColor(ORANGE))
                        recommendationText.text =
                            "Сделайте другое фото при хорошем освещении. " +
                            "Результат не является подтверждённым диагнозом."
                    }
                }
                return@Thread
            }

            // 3. Проверка поддержки PV25
            val prefix = when (speciesName) {
                "Apple" -> "Apple"
                "Grape" -> "Grape"
                "Tomato" -> "Tomato"
                else -> null
            }

            if (prefix == null) {
                runOnUiThread {
                    if (!isFinishing && !isDestroyed) {
                        resultText.text =
                            "🌱 Вид растения: $plantName\n" +
                            "Уверенность: ${(speciesConfidence * 100).toInt()}%\n\n" +
                            "⚠ Диагностика заболеваний для этого вида " +
                            "не поддерживается текущей PV25-моделью."

                        resultText.setTextColor(Color.parseColor(ORANGE))
                        recommendationText.text =
                            "AI_OIAF определил вид растения, но не может " +
                            "надёжно определить его заболевание этой моделью."
                    }
                }
                return@Thread
            }

            // 4. PV25 — только классы определённого растения
            val diseaseOutput = runOnnxModel(main, inputData, environment)

            if (diseaseOutput.size != classNames.size) {
                throw IllegalStateException(
                    "PV25: ожидалось 25 выходов, получено ${diseaseOutput.size}."
                )
            }

            val matchingIndices = classNames.indices.filter {
                classNames[it].startsWith(prefix)
            }

            if (matchingIndices.size < 2) {
                throw IllegalStateException(
                    "В PV25 недостаточно классов для $plantName."
                )
            }

            val selectedLogits = FloatArray(matchingIndices.size) {
                diseaseOutput[matchingIndices[it]]
            }

            val diseaseProbabilities = softmax(selectedLogits)

            val diseaseSorted = diseaseProbabilities.indices.sortedByDescending {
                diseaseProbabilities[it]
            }

            val bestLocalIndex = diseaseSorted[0]
            val secondLocalIndex = diseaseSorted[1]

            val bestIndex = matchingIndices[bestLocalIndex]
            val bestProbability = diseaseProbabilities[bestLocalIndex]
            val secondProbability = diseaseProbabilities[secondLocalIndex]
            val margin = bestProbability - secondProbability

            if (
                bestProbability < MIN_CONFIDENCE ||
                margin < MIN_CONFIDENCE_MARGIN
            ) {
                runOnUiThread {
                    if (!isFinishing && !isDestroyed) {
                        resultText.text =
                            "🌱 Растение: $plantName\n" +
                            "Уверенность вида: ${(speciesConfidence * 100).toInt()}%\n\n" +
                            "⚠ Заболевание определить не удалось надёжно.\n" +
                            "Лучший вариант: ${formatClassName(classNames[bestIndex])}\n" +
                            "Уверенность: ${(bestProbability * 100).toInt()}%"

                        resultText.setTextColor(Color.parseColor(ORANGE))
                        recommendationText.text =
                            "Сделайте чёткое фото листа. " +
                            "Не считайте этот результат подтверждённым диагнозом."
                    }
                }
                return@Thread
            }

            val className = classNames[bestIndex]
            val diagnosis = formatClassName(className)
            val advice = recommendation(className)
            val healthy = className.endsWith("_healthy")

            val diseaseName = if (healthy) {
                "Здоровое растение"
            } else {
                diagnosis.substringAfter(" — ", diagnosis)
            }

            saveHistory(
                AnalysisRecord(
                    diagnosis = diagnosis,
                    confidence = bestProbability,
                    timestamp = System.currentTimeMillis()
                )
            )

            runOnUiThread {
                if (!isFinishing && !isDestroyed) {
                    showAnalysisResult(
                        plantName,
                        diseaseName,
                        bestProbability,
                        advice,
                        healthy
                    )

                    recommendationText.append(
                        "\n\nУверенность определения вида: " +
                        "${(speciesConfidence * 100).toInt()}%"
                    )
                }
            }

        } catch (e: Exception) {
            runOnUiThread {
                if (!isFinishing && !isDestroyed) {
                    resultText.text =
                        "⚠ Ошибка анализа\n\n${e.message ?: "Неизвестная ошибка"}"
                    resultText.setTextColor(Color.parseColor(RED))
                    recommendationText.text =
                        "Проверьте ONNX-модели и их файлы."
                }
            }
        } finally {
            runOnUiThread {
                analysisRunning = false

                if (::selectPhotoButton.isInitialized) {
                    selectPhotoButton.isEnabled = true
                }

                updateAnalyzeButton()
            }
        }
    }.start()
}

                

                        
    
    private fun runOnnxModel(
    session: OrtSession,
    inputData: FloatArray,
    environment: OrtEnvironment
): FloatArray {
    val inputName = session.inputNames.firstOrNull()
        ?: throw IllegalStateException("У ONNX-модели отсутствует вход.")

    val shape = longArrayOf(
        1L,
        3L,
        IMAGE_SIZE.toLong(),
        IMAGE_SIZE.toLong()
    )

    OnnxTensor.createTensor(
        environment,
        FloatBuffer.wrap(inputData),
        shape
    ).use { tensor ->
        session.run(mapOf(inputName to tensor)).use { result ->
            if (result.size() == 0) {
                throw IllegalStateException("ONNX вернул пустой результат.")
            }

            return extractOutput(result.get(0).value)
        }
    }
}

private fun speciesDisplayName(name: String): String {
    return when (name) {
        "Apple" -> "Яблоня"
        "Bell_Pepper" -> "Сладкий перец"
        "Blueberry" -> "Черника"
        "Cherry" -> "Вишня"
        "Corn" -> "Кукуруза"
        "Grape" -> "Виноград"
        "OUT_OF_35" -> "Неизвестный вид"
        "Peach" -> "Персик"
        "Potato" -> "Картофель"
        "Raspberry" -> "Малина"
        "Squash" -> "Тыква"
        "Strawberry" -> "Клубника"
        "Tomato" -> "Томат"
        else -> name
    }
}

    
private fun preprocessImage(bitmap: Bitmap): FloatArray {
    val scale = maxOf(
        IMAGE_SIZE.toFloat() / bitmap.width,
        IMAGE_SIZE.toFloat() / bitmap.height
    )

    val scaledWidth = (bitmap.width * scale).toInt()
    val scaledHeight = (bitmap.height * scale).toInt()

    val resized = Bitmap.createScaledBitmap(
        bitmap,
        scaledWidth,
        scaledHeight,
        true
    )

    val cropped = Bitmap.createBitmap(
        resized,
        (scaledWidth - IMAGE_SIZE) / 2,
        (scaledHeight - IMAGE_SIZE) / 2,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    try {
        val pixels = IntArray(IMAGE_SIZE * IMAGE_SIZE)

        cropped.getPixels(
            pixels,
            0,
            IMAGE_SIZE,
            0,
            0,
            IMAGE_SIZE,
            IMAGE_SIZE
        )

        val output = FloatArray(3 * IMAGE_SIZE * IMAGE_SIZE)

        val meanR = 0.485f
        val meanG = 0.456f
        val meanB = 0.406f
        val stdR = 0.229f
        val stdG = 0.224f
        val stdB = 0.225f

        val planeSize = IMAGE_SIZE * IMAGE_SIZE

        for (i in pixels.indices) {
            val pixel = pixels[i]

            val r = ((pixel shr 16) and 255) / 255f
            val g = ((pixel shr 8) and 255) / 255f
            val b = (pixel and 255) / 255f

            output[i] = (r - meanR) / stdR
            output[planeSize + i] = (g - meanG) / stdG
            output[2 * planeSize + i] = (b - meanB) / stdB
        }

        return output

    } finally {
        if (cropped !== resized) cropped.recycle()
        if (resized !== bitmap) resized.recycle()
    }
}




    private fun extractOutput(value: Any?): FloatArray {
        return when (value) {
            is FloatArray -> value
            is DoubleArray -> FloatArray(value.size) { value[it].toFloat() }
            is FloatBuffer -> {
                val duplicate = value.duplicate()
                FloatArray(duplicate.remaining()).also { duplicate.get(it) }
            }
            is Array<*> -> flattenArray(value)
            else -> throw IllegalStateException(
                "Неподдерживаемый тип ONNX output: ${value?.javaClass?.name}"
            )
        }
    }

    private fun flattenArray(array: Array<*>): FloatArray {
        val values = ArrayList<Float>()

        for (item in array) {
            appendFlattenedValue(item, values)
        }

        return FloatArray(values.size) { values[it] }
    }

    private fun appendFlattenedValue(value: Any?, values: ArrayList<Float>) {
        when (value) {
            is Number -> values.add(value.toFloat())
            is FloatArray -> value.forEach { values.add(it) }
            is DoubleArray -> value.forEach { values.add(it.toFloat()) }
            is Array<*> -> value.forEach { appendFlattenedValue(it, values) }
            null -> Unit
            else -> throw IllegalStateException(
                "Неподдерживаемый вложенный ONNX output."
            )
        }
    }

    private fun softmax(values: FloatArray): FloatArray {
        if (values.isEmpty()) return FloatArray(0)

        var maximum = values[0]

        for (i in 1 until values.size) {
            if (values[i] > maximum) maximum = values[i]
        }

        val exponentials = FloatArray(values.size)
        var sum = 0.0

        for (i in values.indices) {
            val value = exp((values[i] - maximum).toDouble())
            exponentials[i] = value.toFloat()
            sum += value
        }

        if (sum == 0.0) return FloatArray(values.size)

        return FloatArray(values.size) {
            (exponentials[it] / sum).toFloat()
        }
    }

    private fun showAnalysisResult(
    plantName: String,
    diseaseName: String,
    confidence: Float,
    recommendation: String,
    healthy: Boolean
) {
    val percent = (confidence * 100f).toInt()

    val status = if (healthy) {
        "✓ Признаки заболевания не обнаружены"
    } else {
        "⚠ Возможное заболевание"
    }

    resultText.text =
        "$status\n\n" +
        "🌱 Растение: $plantName\n" +
        "🔬 Результат: $diseaseName\n" +
        "Уверенность модели: $percent%"

    resultText.setTextColor(
        Color.parseColor(if (healthy) GREEN_LIGHT else ORANGE)
    )

    recommendationText.text =
        "\nРекомендация:\n$recommendation"
}
        
    private fun formatClassName(name: String): String {
        return when (name) {
            "Apple___Apple_scab" -> "Яблоня — парша"
            "Apple___Black_rot" -> "Яблоня — чёрная гниль"
            "Apple___Cedar_apple_rust" -> "Яблоня — ржавчина"
            "Apple___healthy" -> "Яблоня — здоровый лист"
            "Bell_pepper_leaf_spot" -> "Перец — пятнистость листьев"
            "Blueberry_leaf" -> "Черника — лист"
            "Corn_leaf_blight" -> "Кукуруза — поражение листа"
            "Corn_rust_leaf" -> "Кукуруза — ржавчина листа"
            "Grape___Black_rot" -> "Виноград — чёрная гниль"
            "Grape___Esca_(Black_Measles)" -> "Виноград — эска (чёрная корь)"
            "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)" -> "Виноград — пятнистость листьев"
            "Grape___healthy" -> "Виноград — здоровый лист"
            "Potato_early_blight" -> "Картофель — ранняя пятнистость"
            "Potato_late_blight" -> "Картофель — фитофтороз"
            "Squash_powdery_mildew" -> "Тыква — мучнистая роса"
            "Tomato___Bacterial_spot" -> "Томат — бактериальная пятнистость"
            "Tomato___Early_blight" -> "Томат — ранняя пятнистость"
            "Tomato___Late_blight" -> "Томат — поздняя фитофторная болезнь"
            "Tomato___Leaf_Mold" -> "Томат — плесень листьев"
            "Tomato___Septoria_leaf_spot" -> "Томат — септориоз"
            "Tomato___Spider_mites_Two-spotted_spider_mite" -> "Томат — паутинный клещ"
            "Tomato___Target_Spot" -> "Томат — мишенная пятнистость"
            "Tomato___healthy" -> "Томат — здоровый лист"
            "Tomato_mosaic_virus" -> "Томат — вирус мозаики"
            "Tomato_yellow_leaf_virus" -> "Томат — вирус жёлтой курчавости листьев"
            else -> name
        }
    }

    private fun recommendation(name: String): String {
        return when (name) {
            "Apple___Apple_scab" ->
                "Удалите сильно поражённые части и растительные остатки. Следите за влажностью и вентиляцией."
            "Apple___Black_rot" ->
                "Удалите поражённые части и заражённые растительные остатки. Следите за состоянием дерева."
            "Apple___Cedar_apple_rust" ->
                "Осмотрите новые листья и плоды. При распространении симптомов обратитесь к агроному."
            "Apple___healthy" ->
                "Продолжайте регулярно осматривать растение."
            "Bell_pepper_leaf_spot" ->
                "Удаляйте сильно поражённые листья и избегайте длительного увлажнения листьев."
            "Blueberry_leaf" ->
                "Проверьте листья на дополнительные симптомы и повторите анализ при хорошем освещении."
            "Corn_leaf_blight" ->
                "Удаляйте сильно поражённые листья и следите за распространением симптомов."
            "Corn_rust_leaf" ->
                "Следите за появлением ржавых пятен. При распространении симптомов обратитесь к агроному."
            "Grape___Black_rot" ->
                "Удалите поражённые части и растительные остатки. Улучшите вентиляцию куста."
            "Grape___Esca_(Black_Measles)" ->
                "Осмотрите лозу. При распространении симптомов обратитесь к агроному."
            "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)" ->
                "Удалите сильно поражённые листья и улучшите циркуляцию воздуха."
            "Grape___healthy" ->
                "Продолжайте регулярно наблюдать за растением."
            "Potato_early_blight" ->
                "Удаляйте сильно поражённые листья и растительные остатки. Следите за распространением симптомов."
            "Potato_late_blight" ->
                "Следите за быстрым распространением симптомов и обратитесь к агроному."
            "Squash_powdery_mildew" ->
                "Следите за белым налётом на листьях, улучшите вентиляцию и избегайте чрезмерной влажности."
            "Tomato___Bacterial_spot" ->
                "Удаляйте сильно поражённые листья и избегайте переноса влаги между растениями."
            "Tomato___Early_blight" ->
                "Удаляйте поражённые листья и растительные остатки. Не допускайте длительного увлажнения листьев."
            "Tomato___Late_blight" ->
                "Следите за быстрым распространением симптомов и обратитесь к агроному."
            "Tomato___Leaf_Mold" ->
                "Улучшите вентиляцию и уменьшите влажность вокруг растений."
            "Tomato___Septoria_leaf_spot" ->
                "Удаляйте поражённые листья и избегайте полива по листьям."
            "Tomato___Spider_mites_Two-spotted_spider_mite" ->
                "Проверьте нижнюю сторону листьев и при подтверждении вредителя используйте подходящие методы защиты."
            "Tomato___Target_Spot" ->
                "Удаляйте сильно поражённые листья и улучшайте вентиляцию."
            "Tomato___healthy" ->
                "Продолжайте регулярно осматривать растение."
            "Tomato_mosaic_virus" ->
                "Изолируйте подозрительно поражённое растение и обратитесь к агроному для подтверждения."
            "Tomato_yellow_leaf_virus" ->
                "Проверьте дополнительные симптомы и обратитесь к агроному для подтверждения."
            else ->
                "Сделайте более качественное фото и при необходимости обратитесь к агроному."
        }
    }

    private fun saveHistory(record: AnalysisRecord) {
        val preferences = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val old = preferences.getString(HISTORY_KEY, "") ?: ""

        val line =
            "${record.timestamp}|${record.confidence}|${record.diagnosis.replace("|", "/")}"

        val updated = if (old.isBlank()) line else "$old\n$line"

        preferences.edit()
            .putString(HISTORY_KEY, updated)
            .apply()
    }

    private fun loadHistory(): List<AnalysisRecord> {
        val data = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .getString(HISTORY_KEY, "") ?: ""

        if (data.isBlank()) return emptyList()

        val records = ArrayList<AnalysisRecord>()

        for (line in data.split("\n")) {
            try {
                val parts = line.split("|")

                if (parts.size >= 3) {
                    records.add(
                        AnalysisRecord(
                            diagnosis = parts[2],
                            confidence = parts[1].toFloat(),
                            timestamp = parts[0].toLong()
                        )
                    )
                }
            } catch (_: Exception) {
            }
        }

        return records
    }

    private fun clearHistory() {
        getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .remove(HISTORY_KEY)
            .apply()
    }

    private fun showAnalyses() {
        contentLayout.removeAllViews()

        addTitle(
            "История анализов",
            "Результаты, сохранённые на устройстве"
        )

        val records = loadHistory()

        if (records.isEmpty()) {
            val card = createCard()
            val text = TextView(this).apply {
                text = "Пока нет сохранённых анализов."
                textSize = 15f
                setTextColor(Color.parseColor(TEXT_SECONDARY))
            }

            card.addView(text)
            contentLayout.addView(card)
        } else {
            for (record in records.reversed()) {
                val card = createCard()

                val diagnosis = TextView(this).apply {
                    text = record.diagnosis
                    textSize = 17f
                    setTextColor(Color.WHITE)
                    setTypeface(null, android.graphics.Typeface.BOLD)
                }

                val confidence = TextView(this).apply {
                    text = "Уверенность: ${(record.confidence * 100f).toInt()}%"
                    textSize = 14f
                    setTextColor(Color.parseColor(GREEN_LIGHT))
                }

                val date = TextView(this).apply {
                    text = SimpleDateFormat(
                        "dd.MM.yyyy HH:mm",
                        Locale.getDefault()
                    ).format(Date(record.timestamp))
                    textSize = 12f
                    setTextColor(Color.parseColor(TEXT_SECONDARY))
                }

                card.addView(diagnosis)
                card.addView(confidence)
                card.addView(date)
                contentLayout.addView(card)
            }
        }

        val clear = createSecondaryButton("Очистить историю")
        clear.setOnClickListener {
            AlertDialog.Builder(this)
                .setTitle("Очистить историю?")
                .setMessage("Все сохранённые результаты будут удалены.")
                .setNegativeButton("Отмена", null)
                .setPositiveButton("Удалить") { _, _ ->
                    clearHistory()
                    showAnalyses()
                }
                .show()
        }

        contentLayout.addView(clear, matchParams())
        addFooter()
    }

    private fun showMore() {
        contentLayout.removeAllViews()

        addTitle(
            "Ещё",
            "Настройки и возможности AI_OIAF"
        )

        val card = createCard()

        addFeatureButton(card, "🌐  Язык", "Русский / English / Тоҷикӣ") {
            showLanguageDialog()
        }

        addFeatureButton(card, "ℹ  О приложении", "AI_OIAF — Offline Intelligent Agriculture Farmer") {
            showAboutDialog()
        }

        addFeatureButton(card, "⚙  Настройки Android", "Системные настройки приложения") {
            openAppSettings()
        }

        contentLayout.addView(card)

        val info = createCard()

        val text = TextView(this).apply {
            text =
                "AI_OIAF работает локально на устройстве.\n\n" +
                    "MobileNetV3 распознаёт 25 классов растений и заболеваний.\n\n" +
                    "Plant Filter помогает определить, изображено ли растение."
            textSize = 14f
            setTextColor(Color.parseColor(TEXT_SECONDARY))
        }

        info.addView(text)
        contentLayout.addView(info)
        addFooter()
    }

    private fun addTitle(title: String, subtitle: String) {
        val titleView = TextView(this).apply {
            text = title
            textSize = 25f
            setTextColor(Color.WHITE)
            setTypeface(null, android.graphics.Typeface.BOLD)
        }

        contentLayout.addView(titleView)

        val subtitleView = TextView(this).apply {
            text = subtitle
            textSize = 14f
            setTextColor(Color.parseColor(TEXT_SECONDARY))
            setPadding(0, dp(4), 0, dp(14))
        }

        contentLayout.addView(subtitleView)
    }

    private fun addSectionTitle(text: String) {
        val view = TextView(this).apply {
            this.text = text
            textSize = 18f
            setTextColor(Color.WHITE)
            setTypeface(null, android.graphics.Typeface.BOLD)
            setPadding(dp(2), dp(18), dp(2), dp(8))
        }

        contentLayout.addView(view)
    }

    private fun addFooter() {
        val footer = TextView(this).apply {
            text =
                "\nAI_OIAF • Offline Intelligent Agriculture Farmer\n" +
                    "Developed by Anushervon Amonov"
            textSize = 11f
            gravity = Gravity.CENTER
            setTextColor(Color.parseColor("#71867A"))
            setPadding(0, dp(24), 0, dp(8))
        }

        contentLayout.addView(footer)
    }

    private fun createCard(): LinearLayout {
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(14), dp(14), dp(14), dp(14))
            setBackgroundColor(Color.parseColor(CARD_COLOR))
        }

        val params = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT
        )

        params.setMargins(0, dp(6), 0, dp(12))
        card.layoutParams = params

        return card
    }

    private fun createPrimaryButton(text: String): Button {
        return Button(this).apply {
            this.text = text
            textSize = 15f
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.parseColor(GREEN))
            isAllCaps = false
            minHeight = dp(52)
        }
    }

    private fun createSecondaryButton(text: String): Button {
        return Button(this).apply {
            this.text = text
            textSize = 14f
            setTextColor(Color.parseColor(GREEN_LIGHT))
            setBackgroundColor(Color.parseColor(CARD_COLOR_2))
            isAllCaps = false
            minHeight = dp(48)
        }
    }

    private fun createResultText(): TextView {
        return TextView(this).apply {
            textSize = 15f
            setTextColor(Color.parseColor(TEXT_SECONDARY))
            setPadding(0, dp(12), 0, dp(4))
        }
    }

    private fun addFeatureButton(
        parent: LinearLayout,
        title: String,
        description: String,
        action: () -> Unit
    ) {
        val button = Button(this).apply {
            text = "$title\n$description"
            textSize = 14f
            gravity = Gravity.START or Gravity.CENTER_VERTICAL
            setTextColor(Color.parseColor(TEXT_PRIMARY))
            setBackgroundColor(Color.TRANSPARENT)
            isAllCaps = false
            minHeight = dp(62)
            setOnClickListener { action() }
        }

        parent.addView(
            button,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(62)
            )
        )
    }

    private fun matchParams(): LinearLayout.LayoutParams {
        val params = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT
        )

        params.setMargins(0, dp(4), 0, dp(10))
        return params
    }

    private fun dp(value: Int): Int {
        return (value * resources.displayMetrics.density).toInt()
    }

    private fun showFeedbackDialog() {
        val options = arrayOf(
            "Результат похож на правильный",
            "Результат, скорее всего, неправильный",
            "Не уверен"
        )

        AlertDialog.Builder(this)
            .setTitle("Отзыв об анализе")
            .setItems(options) { _, which ->
                val feedback = options[which]
                val old = getSharedPreferences(
                    PREFS_NAME,
                    Context.MODE_PRIVATE
                ).getString(FEEDBACK_KEY, "") ?: ""

                val line = "${System.currentTimeMillis()}|$feedback"
                val updated = if (old.isBlank()) line else "$old\n$line"

                getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                    .edit()
                    .putString(FEEDBACK_KEY, updated)
                    .apply()

                Toast.makeText(
                    this,
                    "Спасибо. Отзыв сохранён на устройстве.",
                    Toast.LENGTH_SHORT
                ).show()
            }
            .setNegativeButton("Отмена", null)
            .show()
    }

    private fun startVoiceRecognition() {
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(
                RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                RecognizerIntent.LANGUAGE_MODEL_FREE_FORM
            )
            putExtra(
                RecognizerIntent.EXTRA_LANGUAGE,
                Locale.getDefault().toLanguageTag()
            )
            putExtra(
                RecognizerIntent.EXTRA_PROMPT,
                "Скажите свой вопрос"
            )
        }

        try {
            startActivityForResult(intent, REQUEST_VOICE)
        } catch (_: Exception) {
            Toast.makeText(
                this,
                "Голосовой ввод недоступен.",
                Toast.LENGTH_LONG
            ).show()
        }
    }

    private fun showVoiceResult(text: String) {
        AlertDialog.Builder(this)
            .setTitle("Voice AI")
            .setMessage("Вы сказали:\n\n$text")
            .setPositiveButton("Использовать в чате") { _, _ ->
                showChatDialog(text)
            }
            .setNegativeButton("Закрыть", null)
            .show()
    }

    private fun showChatDialog(initialText: String = "") {
    val input = EditText(this).apply {
        hint = "Например: как определить болезнь винограда?"
        setText(initialText)
        setTextColor(Color.WHITE)
        setHintTextColor(Color.GRAY)
        gravity = Gravity.TOP
        setPadding(dp(12), dp(12), dp(12), dp(12))
        minLines = 3
    }

    val container = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(dp(20), dp(4), dp(20), dp(4))
        addView(
            input,
            LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(120)
            )
        )
    }

    AlertDialog.Builder(this)
        .setTitle("AI_OIAF Chat")
        .setView(container)
        .setNegativeButton("Отмена", null)
        .setPositiveButton("Отправить", null)
        .create()
        .also { dialog ->
            dialog.setOnShowListener {
                dialog.getButton(AlertDialog.BUTTON_POSITIVE)
                    .setOnClickListener {
                        val question = input.text.toString().trim()

                        if (question.isEmpty()) {
                            input.error = "Введите вопрос"
                            return@setOnClickListener
                        }

                        val modelPath = localAI.getModelPath()

                        if (modelPath == null ||
                            !localAI.isTokenizerImported()
                        ) {
                            Toast.makeText(
                                this,
                                "Импортируйте модель Qwen и tokenizer.json",
                                Toast.LENGTH_LONG
                            ).show()
                            return@setOnClickListener
                        }

                        dialog.dismiss()

                        val progressDialog = AlertDialog.Builder(this)
                            .setTitle("AI_OIAF")
                            .setMessage(
                                "Qwen формирует ответ локально...\n\n" +
                                    "Первый запуск может занять некоторое время."
                            )
                            .setNegativeButton("Закрыть", null)
                            .create()

                        progressDialog.show()

                        Thread {
                            var answer = ""
                            var errorMessage: String? = null

                            try {
                                val tokenizer = localAI.createTokenizer()

                                val languageInstruction = when (currentLanguage) {
    "en" ->
        "You are AI_OIAF, an offline agricultural assistant. " +
        "Always answer in clear, natural English."

    "tj" ->
        "Ту AI_OIAF, ёрдамчии кишоварзии офлайн ҳастӣ. " +
        "Ҳамеша бо забони дурусти тоҷикӣ ҷавоб деҳ. " +
        "Ҷавобҳо бояд равшан, табиӣ ва фаҳмо бошанд."

    else ->
        "Ты AI_OIAF, офлайн-помощник фермера. " +
        "Всегда отвечай на грамотном русском языке."
}

val prompt =
    "<|im_start|>system\n" +
    languageInstruction +
    "\nТы специализируешься на сельском хозяйстве, " +
    "болезнях растений и уходе за культурами. " +
    "Отвечай непосредственно на вопрос. " +
    "Не выдумывай факты и не утверждай диагноз без достаточных данных. " +
    "Если информации недостаточно, объясни это.\n" +
    "<|im_end|>\n" +
    "<|im_start|>user\n" +
    question +
    "\n<|im_end|>\n" +
    "<|im_start|>assistant\n"

val promptIds = tokenizer.encode(prompt)
                                if (promptIds.isEmpty()) {
                                    throw IllegalStateException(
                                        "Токенизатор не создал токены для запроса."
                                    )
                                }

                                val generatedIds = ArrayList<Int>()

                                OnnxModel(this, modelPath).use { model: OnnxModel ->
                                    model.generate(promptIds) { tokenId ->
                                        generatedIds.add(tokenId)
                                    }
                                }

                                answer = tokenizer.decode(
    generatedIds.toIntArray()
).trim()
                                if (answer.isBlank()) {
                                    answer =
                                        "Qwen не сформировал текстовый ответ. " +
                                        "Проверьте совместимость токенизатора и модели."
                                }
                            } catch (e: Exception) {
                                errorMessage =
                                    "${e.javaClass.simpleName}: " +
                                    (e.message ?: "Неизвестная ошибка")
                            }

                            runOnUiThread {
                                if (isFinishing || isDestroyed) {
                                    return@runOnUiThread
                                }

                                if (progressDialog.isShowing) {
                                    progressDialog.dismiss()
                                }

                                val finalMessage = errorMessage?.let {
                                    "Не удалось получить ответ Qwen.\n\n$it"
                                } ?: answer

                                AlertDialog.Builder(this)
                                    .setTitle(
                                        if (errorMessage == null) {
                                            "AI_OIAF — ответ"
                                        } else {
                                            "Ошибка Qwen"
                                        }
                                    )
                                    .setMessage(finalMessage)
                                    .setPositiveButton("OK", null)
                                    .setNeutralButton("Задать ещё вопрос") { _, _ ->
                                        showChatDialog()
                                    }
                                    .show()
                            }
                        }.start()
                    }
            }

            dialog.show()
        }
}

    private fun showLearningInfo() {
        val feedbackCount = (
            getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                .getString(FEEDBACK_KEY, "") ?: ""
            ).lines().count { it.isNotBlank() }

        AlertDialog.Builder(this)
            .setTitle("AI Learning")
            .setMessage(
                "Количество сохранённых отзывов: $feedbackCount\n\n" +
                    "Отзывы сохраняются локально. Автоматического переобучения MobileNetV3 прямо на телефоне нет."
            )
            .setPositiveButton("Понятно", null)
            .show()
    }

    private fun showSmartSyncInfo() {
        AlertDialog.Builder(this)
            .setTitle("Smart Sync")
            .setMessage(
                "Smart Sync предназначен для обновления базы знаний и моделей при наличии интернета и с разрешения пользователя.\n\n" +
                    "Автоматическая синхронизация пока не подключена."
            )
            .setPositiveButton("Понятно", null)
            .show()
    }

    private fun showEmergencyDialog() {
        AlertDialog.Builder(this)
            .setTitle("Emergency Mode")
            .setMessage(
                "Режим экстренной помощи пока не выполняет автоматические звонки или отправку сообщений.\n\n" +
                    "Откройте настройки приложения, чтобы проверить доступные разрешения."
            )
            .setNegativeButton("Отмена", null)
            .setPositiveButton("Настройки") { _, _ ->
                openAppSettings()
            }
            .show()
    }

    private fun showLanguageDialog() {
        val languages = arrayOf("Русский", "English", "Тоҷикӣ")

        AlertDialog.Builder(this)
            .setTitle("Язык")
            .setSingleChoiceItems(
                languages,
                when (currentLanguage) {
                    "en" -> 1
                    "tj" -> 2
                    else -> 0
                }
            ) { dialog, which ->
                currentLanguage = when (which) {
                    1 -> "en"
                    2 -> "tj"
                    else -> "ru"
                }

                dialog.dismiss()

                Toast.makeText(
                    this,
                    "Выбран язык: ${languages[which]}. Полный перевод интерфейса ещё не подключён.",
                    Toast.LENGTH_LONG
                ).show()
            }
            .setNegativeButton("Закрыть", null)
            .show()
    }

    private fun showAboutDialog() {
        AlertDialog.Builder(this)
            .setTitle("AI_OIAF")
            .setMessage(
                "Offline Intelligent Agriculture Farmer\n\n" +
                    "Offline AI assistant for agriculture.\n\n" +
                    "MobileNetV3 • 25 classes\n\n" +
                    "Developed by Anushervon Amonov"
            )
            .setPositiveButton("OK", null)
            .show()
    }

    private fun openAppSettings() {
        try {
            val intent = Intent(
                Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                Uri.parse("package:$packageName")
            )
            startActivity(intent)
        } catch (_: Exception) {
            startActivity(Intent(Settings.ACTION_SETTINGS))
        }
    }

    private fun createQwenImportSection(): LinearLayout {
    val section = createCard()

    val title = TextView(this).apply {
        text = "Локальный AI — Qwen"
        textSize = 18f
        setTextColor(Color.parseColor(TEXT_PRIMARY))
        setTypeface(null, android.graphics.Typeface.BOLD)
    }

    val description = TextView(this).apply {
        text = "Импортируйте модель и токенизатор для подготовки локального AI."
        textSize = 13f
        setTextColor(Color.parseColor(TEXT_SECONDARY))
    }

    val modelButton = createSecondaryButton("Импортировать модель Qwen")
    modelButton.setOnClickListener {
        requestQwenModel.launch(arrayOf("*/*"))
    }

    val tokenizerButton = createSecondaryButton("Импортировать токенизатор")
    tokenizerButton.setOnClickListener {
        requestQwenTokenizer.launch(arrayOf("*/*"))
    }

    val status = TextView(this).apply {
        text = getQwenImportStatus()
        textSize = 13f
        setTextColor(Color.parseColor(GREEN_LIGHT))
    }

    val inspectButton = createSecondaryButton("Проверить модель Qwen")

    inspectButton.setOnClickListener {
        if (!localAI.isModelImported()) {
            status.text = "Сначала импортируйте model_q4f16.onnx"
            return@setOnClickListener
        }

        status.text = "Проверка модели…"
        inspectButton.isEnabled = false

        Thread {
            val result = localAI.inspectModel()

            runOnUiThread {
                status.text = result
                inspectButton.isEnabled = true
            }
        }.start()
    }

    section.addView(title)
    section.addView(description)
    section.addView(modelButton, matchParams())
    section.addView(tokenizerButton, matchParams())
    section.addView(inspectButton, matchParams())
    section.addView(status)

    return section
}

    private fun getQwenImportStatus(): String {
        val modelImported = localAI.isModelImported()
        val tokenizerImported = localAI.isTokenizerImported()

        return when {
            modelImported && tokenizerImported ->
                "✓ Модель и токенизатор импортированы"
            modelImported ->
                "✓ Модель импортирована\nТокенизатор ещё не импортирован"
            tokenizerImported ->
                "✓ Токенизатор импортирован\nМодель ещё не импортирована"
            else ->
                "Модель и токенизатор ещё не импортированы"
        }
    }
        private fun loadBitmap(uri: Uri): Bitmap {
        val inputStream = contentResolver.openInputStream(uri) 
            ?: throw IllegalStateException("Не удалось открыть изображение")
        
        val bitmap = BitmapFactory.decodeStream(inputStream)
        inputStream.close()

        if (bitmap == null) {
            throw IllegalStateException("Не удалось декодировать изображение")
        }

        val orientation = try {
            val pfd = contentResolver.openFileDescriptor(uri, "r")
            if (pfd != null) {
                val exif = ExifInterface(pfd.fileDescriptor)
                val result = exif.getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
                pfd.close()
                result
            } else {
                ExifInterface.ORIENTATION_NORMAL
            }
        } catch (_: Exception) {
            ExifInterface.ORIENTATION_NORMAL
        }

        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f)
                matrix.postScale(-1f, 1f)
            }
        }

        return if (!matrix.isIdentity) {
            Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true).also {
                if (it !== bitmap) bitmap.recycle()
            }
        } else {
            bitmap
            
        }
    }
  }