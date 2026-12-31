package ai.glint.app.engine

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import java.io.File
import java.util.concurrent.TimeUnit

/**
 * Keeps the Rust engine (`libglint.so`, an executable) alive in its own
 * process while Glint is in use. Running as a foreground service stops
 * Android's low-memory killer from reclaiming the weights the model holds.
 */
class EngineService : Service() {
    private var proc: Process? = null
    private var wake: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        startForegroundCompat()
        if (intent?.action == ACTION_RESTART || proc?.isAlive != true) launch()
        return START_STICKY
    }

    private fun launch() {
        // Stop and wait for the old engine first: it must release its RAM and port 8377.
        stopEngine()
        val bin = File(applicationInfo.nativeLibraryDir, "libglint.so")
        val model = Paths.model(this)
        if (!bin.exists() || !model.exists()) return
        val budget = Prefs.budgetGb(this)
        val cmd = mutableListOf(
            bin.absolutePath, "serve", model.absolutePath,
            "--tokenizer", Paths.tokenizer(this).absolutePath,
            "--port", PORT.toString(),
            "--ctx", Prefs.context(this).toString(),
            "--draft", Prefs.draft(this).toString(),
            "--sessions", File(filesDir, "sessions").absolutePath,
        )
        if (Prefs.threads(this) > 0) cmd += listOf("--threads", Prefs.threads(this).toString())
        if (budget > 0f) cmd += listOf("--budget-gb", budget.toString())
        val pb = ProcessBuilder(cmd).redirectErrorStream(true)
        // lets the engine find the Adreno OpenCL driver and bundled QNN HTP NPU
        // libraries (it falls back to the CPU if it can't)
        val libDir = applicationInfo.nativeLibraryDir
        pb.environment()["LD_LIBRARY_PATH"] = "$libDir:/vendor/lib64:/system/vendor/lib64:/system/lib64"
        // FastRPC looks for the Hexagon HTP skel library on this path. The app's
        // native library dir works when world-readable; also try the shared
        // /data/local/tmp location used by QNN sample apps.
        val dspDir = File("/data/local/tmp/glint-qnn")
        runCatching {
            dspDir.mkdirs()
            dspDir.setReadable(true, false)
            dspDir.setExecutable(true, false)
            for (name in listOf("libQnnHtpV73Skel.so", "libQnnHtpV73Stub.so", "libQnnHtpV73CalculatorStub.so")) {
                val src = File(libDir, name)
                val dst = File(dspDir, name)
                if (src.exists() && (!dst.exists() || dst.length() != src.length())) {
                    src.copyTo(dst, overwrite = true)
                    dst.setReadable(true, false)
                    dst.setExecutable(true, false)
                }
            }
        }
        pb.environment()["ADSP_LIBRARY_PATH"] =
            "${dspDir.absolutePath};$libDir;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"
        pb.redirectOutput(File(filesDir, "engine.log"))
        proc = pb.start()
        wake = (getSystemService(Context.POWER_SERVICE) as PowerManager)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "glint:engine").apply { acquire() }
    }

    /** Destroy the engine process and wait until it is gone. */
    private fun stopEngine() {
        val p = proc
        proc = null
        if (p != null) {
            p.destroy()
            try {
                if (!p.waitFor(3, TimeUnit.SECONDS)) {
                    p.destroyForcibly()
                    p.waitFor(2, TimeUnit.SECONDS)
                }
            } catch (_: Exception) {
            }
        }
        wake?.let { if (it.isHeld) it.release() }
        wake = null
    }

    override fun onDestroy() {
        stopEngine()
        super.onDestroy()
    }

    private fun startForegroundCompat() {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL, "Glint engine", NotificationManager.IMPORTANCE_LOW)
        )
        val n = Notification.Builder(this, CHANNEL)
            .setContentTitle("Glint is running on-device")
            .setContentText("Muse Glimmer 1.5 30B · nothing leaves your phone")
            .setSmallIcon(android.R.drawable.star_on)
            .setOngoing(true)
            .build()
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(1, n)
        }
    }

    companion object {
        const val PORT = 8377
        const val CHANNEL = "engine"
        fun start(ctx: Context) {
            ctx.startForegroundService(Intent(ctx, EngineService::class.java))
        }
        const val ACTION_RESTART = "ai.glint.app.action.RESTART_ENGINE"
        /** Ask the running service to replace the engine; the service stops the old
         *  process and waits for it before starting a new one. */
        fun restart(ctx: Context) {
            ctx.startForegroundService(Intent(ctx, EngineService::class.java).setAction(ACTION_RESTART))
        }
    }
}

object Paths {
    fun dir(ctx: Context): File = (ctx.getExternalFilesDir(null) ?: ctx.filesDir).also { it.mkdirs() }
    fun model(ctx: Context) = File(dir(ctx), "glimmer-1.5-30b.glint")
    fun tokenizer(ctx: Context) = File(dir(ctx), "tokenizer.json")
    fun meta(ctx: Context) = File(dir(ctx), "meta").also { it.mkdirs() }
    /** DFlash-2 drafter lives next to the model; the engine picks it up automatically. */
    fun drafter(ctx: Context) = File(dir(ctx), "assistant").also { it.mkdirs() }
    fun drafterReady(ctx: Context) = File(drafter(ctx), "model.safetensors").let { it.exists() && it.length() == DRAFTER_BYTES } &&
        File(drafter(ctx), "config.json").exists()
    const val DRAFTER_BYTES = 1750416504L
}

object Prefs {
    private fun p(ctx: Context) = ctx.getSharedPreferences("glint", Context.MODE_PRIVATE)
    fun budgetGb(ctx: Context) = p(ctx).getFloat("budget_gb", 0f) // 0 = auto
    fun threads(ctx: Context) = p(ctx).getInt("threads", 0)       // 0 = engine picks the big cores (1x X4 + 4x A720)
    fun context(ctx: Context) = p(ctx).getInt("ctx", 32768)
    fun draft(ctx: Context) = p(ctx).getInt("draft", 15)
    fun effort(ctx: Context) = p(ctx).getString("effort", "high") ?: "high"
    fun setEffort(ctx: Context, e: String) = p(ctx).edit().putString("effort", e).apply()
    fun setBudget(ctx: Context, gb: Float) = p(ctx).edit().putFloat("budget_gb", gb).apply()
    fun keepScreenOn(ctx: Context) = p(ctx).getBoolean("keep_screen_on", true)
    fun setKeepScreenOn(ctx: Context, v: Boolean) = p(ctx).edit().putBoolean("keep_screen_on", v).apply()
}
