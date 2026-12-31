package ai.glint.app.ui

import android.annotation.SuppressLint
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.provider.Settings
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import ai.glint.app.ChatViewModel
import ai.glint.app.engine.EngineService
import ai.glint.app.engine.GlintClient
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/** Xiaomi / HyperOS helpers: these screens exist on the Poco F6 but move between versions. */
object HyperOS {
    val isXiaomi: Boolean get() = Build.MANUFACTURER.equals("Xiaomi", true) || Build.BRAND.equals("POCO", true) || Build.BRAND.equals("Redmi", true)

    fun open(ctx: Context, vararg intents: Intent): Boolean {
        for (i in intents) {
            try {
                ctx.startActivity(i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)); return true
            } catch (_: Exception) {
            }
        }
        return false
    }

    fun appDetails(ctx: Context) = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:${ctx.packageName}"))

    fun ignoringBattery(ctx: Context) = (ctx.getSystemService(Context.POWER_SERVICE) as PowerManager).isIgnoringBatteryOptimizations(ctx.packageName)

    @SuppressLint("BatteryLife")
    fun battery(ctx: Context) = open(
        ctx,
        Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:${ctx.packageName}")),
        Intent("miui.intent.action.HIDDEN_APPS_CONFIG_ACTIVITY").putExtra("package_name", ctx.packageName).putExtra("package_label", "Glint"),
        appDetails(ctx),
    )

    fun autostart(ctx: Context) = open(
        ctx,
        Intent().setComponent(ComponentName("com.miui.securitycenter", "com.miui.permcenter.autostart.AutoStartManagementActivity")),
        appDetails(ctx),
    )

    fun gameTurbo(ctx: Context) = open(
        ctx,
        Intent().setComponent(ComponentName("com.miui.securitycenter", "com.miui.gamebooster.ui.GameBoosterMainActivity")),
        Intent().setComponent(ComponentName("com.miui.securitycenter", "com.miui.gamebooster.GameBoosterMainActivity")),
        ctx.packageManager.getLaunchIntentForPackage("com.miui.securitycenter") ?: appDetails(ctx),
    )

    fun memoryExtension(ctx: Context) = open(
        ctx,
        Intent().setComponent(ComponentName("com.android.settings", "com.android.settings.Settings\$MemoryExtensionSettingsActivity")),
        Intent(Settings.ACTION_SETTINGS),
    )

    fun thermal(ctx: Context): Pair<Int, Float> {
        val pm = ctx.getSystemService(Context.POWER_SERVICE) as PowerManager
        val status = pm.currentThermalStatus
        val headroom = if (Build.VERSION.SDK_INT >= 30) pm.getThermalHeadroom(10) else Float.NaN
        return status to headroom
    }

    fun thermalLabel(status: Int) = when (status) {
        PowerManager.THERMAL_STATUS_NONE -> "cool"
        PowerManager.THERMAL_STATUS_LIGHT -> "warm"
        PowerManager.THERMAL_STATUS_MODERATE -> "hot (HyperOS is slowing the cores)"
        PowerManager.THERMAL_STATUS_SEVERE -> "very hot (heavily throttled)"
        else -> "critical"
    }
}

@Composable
fun PhoneSetupPanel(vm: ChatViewModel) {
    val ctx = LocalContext.current
    val s = vm.status
    var tick by remember { mutableStateOf(0) }
    LaunchedEffect(Unit) { while (true) { delay(3000); tick++ } }
    val battOk = remember(tick) { HyperOS.ignoringBattery(ctx) }
    val (therm, head) = remember(tick) { HyperOS.thermal(ctx) }
    Panel("Phone setup${if (HyperOS.isXiaomi) " (HyperOS)" else ""}", Modifier.fillMaxWidth()) {
        Big(if (battOk && s.flashSwapGb <= 0.0) "Ready" else "A few switches to flip")
        Spacer(Modifier.height(6.dp))
        Small("Phone temperature: ${HyperOS.thermalLabel(therm)}" + if (!head.isNaN()) " · %.0f%% of the way to throttling".format(head * 100) else "")
        Spacer(Modifier.height(10.dp))
        SetupRow(
            if (battOk) "Battery: no restrictions ✓" else "Battery: set to No restrictions",
            "Stops HyperOS freezing the engine mid-answer.",
            if (battOk) null else "Open" to { HyperOS.battery(ctx) }
        )
        if (HyperOS.isXiaomi) {
            SetupRow("Autostart: allow", "HyperOS kills background engines unless Glint may autostart.", "Open" to { HyperOS.autostart(ctx) })
            SetupRow("Game Turbo: add Glint", "Security → Game Turbo → + → Glint. Gives the X4 and A720 cores HyperOS's performance profile while Glint is open.", "Open" to { HyperOS.gameTurbo(ctx) })
            SetupRow("Battery → Performance mode: on", "Higher sustained clocks. Uses more battery while answering.", "Open" to { HyperOS.open(ctx, Intent(Intent.ACTION_POWER_USAGE_SUMMARY), Intent(Settings.ACTION_SETTINGS)) })
        }
        if (s.flashSwapGb > 0.0) {
            SetupRow(
                "Memory extension: turn off (%.0f GB on)".format(s.flashSwapGb),
                "It swaps RAM onto the same storage Glint streams the model from, so the two fight. Settings → Additional settings → Memory extension.",
                "Open" to { HyperOS.memoryExtension(ctx) }
            )
        }
        if (s.swappedGb > 0.1) {
            SetupRow(
                "%.1f GB of Glint's memory was swapped out".format(s.swappedGb),
                "HyperOS squeezed it out of RAM, which is slower than streaming. Glint lowers the RAM plan by itself within a minute; the speed test can tune it again.",
                null
            )
        }
    }
}

@Composable
private fun SetupRow(title: String, detail: String, action: Pair<String, () -> Unit>?) {
    Row(Modifier.fillMaxWidth().padding(vertical = 6.dp)) {
        Column(Modifier.weight(1f).padding(end = 8.dp)) {
            Text(title, style = MaterialTheme.typography.bodyLarge, color = LocalGlint.current.text)
            Small(detail)
        }
        if (action != null) Chip(action.first) { action.second() }
    }
}

@Composable
fun SpeedTestPanel(vm: ChatViewModel) {
    val ctx = LocalContext.current
    val s = vm.status
    val scope = rememberCoroutineScope()
    val clip = LocalClipboardManager.current
    Panel("Speed test", Modifier.fillMaxWidth()) {
        when (s.tuneState) {
            "running" -> {
                Big("Measuring…")
                Small(s.tuneMessage.ifEmpty { "Storage, cores, GPU, NPU (when bundled), then a short reply. About 2 minutes; keep Glint open." })
            }
            "done" -> {
                Big("Tuned for this phone")
                Small(s.tuneNote.ifEmpty { "The new settings are active. Copy the report if you want to share it." })
                Spacer(Modifier.height(8.dp))
                SelectionContainer {
                    Text(s.tuneText, fontFamily = FontFamily.Monospace, fontSize = 11.sp, color = LocalGlint.current.text)
                }
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Chip("Copy report") { clip.setText(AnnotatedString(s.tuneText)) }
                    Chip("Restart engine") { EngineService.restart(ctx) }
                    Chip("Run again") { scope.launch { GlintClient.startTune() } }
                }
            }
            "error" -> {
                Big("Speed test failed")
                Small(s.tuneMessage)
                Spacer(Modifier.height(8.dp))
                Chip("Try again") { scope.launch { GlintClient.startTune() } }
            }
            else -> {
                Big("Tune Glint to your phone")
                Small("Measures flash reads, the X4/A720 cores, the Adreno GPU and, when the QNN libraries are bundled, the Hexagon NPU; applies the best settings and times a short reply.")
                Spacer(Modifier.height(8.dp))
                Chip(if (s.state == "ready") "Run speed test" else "Waiting for the engine…") {
                    if (s.state == "ready") scope.launch { GlintClient.startTune() }
                }
            }
        }
    }
}
