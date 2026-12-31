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
import org.json.JSONObject
import java.io.File
import java.util.Locale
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
        // The speed test writes the NPU share it chose to glint-tune.json next to
        // the model. Pass it with the engine's --npu flag; when the NPU switch is
        // off, "--npu off" keeps the engine on the Adreno GPU and the CPU.
        if (!Prefs.npuEnabled(this)) {
            cmd += listOf("--npu", "off")
        } else {
            val share = tunedNpuShare(this)
            if (share > 0f) {
                // The engine stores shares in 1/1000 steps (0.1%) and rejects a
                // positive share below 0.0005. Round here to the same steps and
                // pass "off" when it rounds to 0 or "1.000" (all rows) at 1.
                val milli = Math.round(share * 1000f)
                if (milli <= 0) {
                    cmd += listOf("--npu", "off")
                } else {
                    cmd += listOf("--npu", String.format(Locale.US, "%.3f", milli / 1000f))
                }
            }
        }
        val pb = ProcessBuilder(cmd).redirectErrorStream(true)
        // lets the engine find the Adreno OpenCL driver and bundled QNN HTP NPU
        // libraries (it falls back to the CPU if it can't)
        val libDir = applicationInfo.nativeLibraryDir
        pb.environment()["LD_LIBRARY_PATH"] = "$libDir:/vendor/lib64:/system/vendor/lib64:/system/lib64"
        // The engine dlopens libQnnHtp.so from the native library dir (it also
        // checks this folder by itself; GLINT_QNN_LIB_DIR makes it explicit), and
        // FastRPC looks for the bundled Hexagon skeleton (libQnnHtpV73Skel.so) on
        // ADSP_LIBRARY_PATH. Nothing is copied to /data/local/tmp: an app cannot
        // write there, and extractNativeLibs already puts the files in libDir.
        pb.environment()["GLINT_QNN_LIB_DIR"] = libDir
        pb.environment()["ADSP_LIBRARY_PATH"] =
            "$libDir;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"
        pb.redirectOutput(File(filesDir, "engine.log"))
        proc = pb.start()
        wake = (getSystemService(Context.POWER_SERVICE) as PowerManager)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "glint:engine").apply { acquire() }
    }

    /** NPU share the speed test wrote to glint-tune.json (0 when there is none). */
    private fun tunedNpuShare(ctx: Context): Float {
        val f = File(Paths.dir(ctx), "glint-tune.json")
        val share = runCatching {
            val j = JSONObject(f.readText())
            if (j.optInt("version", 1) >= 3) j.optDouble("npu_share", 0.0) else 0.0
        }.getOrDefault(0.0)
        return if (share.isFinite() && share > 0.0) share.toFloat().coerceAtMost(1f) else 0f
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
        /** True when this APK carries the QNN HTP runtime for the Hexagon NPU. */
        fun hasQnnRuntime(ctx: Context): Boolean = File(ctx.applicationInfo.nativeLibraryDir, "libQnnHtp.so").isFile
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
    /** true (default): pass the tuned NPU share; false: start the engine with --npu off. */
    fun npuEnabled(ctx: Context) = p(ctx).getBoolean("npu_enabled", true)
    fun setNpuEnabled(ctx: Context, v: Boolean) = p(ctx).edit().putBoolean("npu_enabled", v).apply()
    fun keepScreenOn(ctx: Context) = p(ctx).getBoolean("keep_screen_on", true)
    fun setKeepScreenOn(ctx: Context, v: Boolean) = p(ctx).edit().putBoolean("keep_screen_on", v).apply()
}
