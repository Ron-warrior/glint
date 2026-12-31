package ai.glint.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import ai.glint.app.ChatViewModel
import ai.glint.app.engine.EngineService
import ai.glint.app.engine.Prefs

/** Home: glanceable panels about the engine. */
@Composable
fun HomeScreen(vm: ChatViewModel, onBack: () -> Unit) {
    val g = LocalGlint.current
    val ctx = LocalContext.current
    val s = vm.status
    val npuBundled = remember { EngineService.hasQnnRuntime(ctx) }
    var npuOn by remember { mutableStateOf(Prefs.npuEnabled(ctx)) }
    Column(Modifier.fillMaxSize().background(g.bg).systemBarsPadding()) {
        Row(Modifier.fillMaxWidth().height(56.dp).padding(horizontal = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Outlined.ArrowBack, "Back", tint = g.text) }
            Text("Home", style = MaterialTheme.typography.titleMedium, color = g.text)
        }
        Column(Modifier.verticalScroll(rememberScrollState()).padding(14.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                Panel("Model", Modifier.weight(1f)) {
                    Big("30B")
                    Small("Muse Glimmer 1.5 · Meta's QAT INT4 weights, unmodified")
                }
                Panel("Engine", Modifier.weight(1f)) {
                    Big(s.state.replaceFirstChar { it.uppercase() })
                    Small(if (s.state == "ready") "glint · 127.0.0.1:${EngineService.PORT}" else s.message.take(60))
                }
            }
            SpeedTestPanel(vm)
            Panel("Memory plan", Modifier.fillMaxWidth()) {
                if (s.layersTotal > 0) {
                    Big("${s.layersInRam} of ${s.layersTotal} layers in RAM")
                    Spacer(Modifier.height(8.dp))
                    LinearProgressIndicator(
                        progress = { s.layersInRam.toFloat() / s.layersTotal },
                        color = g.accent, trackColor = g.hairline, modifier = Modifier.fillMaxWidth().clip(CircleShape)
                    )
                    Spacer(Modifier.height(8.dp))
                    Small("%.1f GB for weights · %.1f GB streamed from UFS 4.0 per pass".format(s.budgetGb, s.streamedGb))
                } else Small("Available once the engine has loaded.")
            }
            Panel("RAM for weights", Modifier.fillMaxWidth()) {
                var gb by remember { mutableStateOf(Prefs.budgetGb(ctx)) }
                Big(if (gb <= 0f) "Auto" else "%.1f GB".format(gb))
                Small("More RAM keeps more layers resident and answers faster; too much and Android may close other apps.")
                Spacer(Modifier.height(8.dp))
                Slider(value = gb, onValueChange = { gb = (it * 2).toInt() / 2f }, valueRange = 0f..9f, steps = 17)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Chip("Apply & restart engine") { Prefs.setBudget(ctx, gb); EngineService.restart(ctx) }
                    Chip("Auto") { gb = 0f; Prefs.setBudget(ctx, 0f); EngineService.restart(ctx) }
                }
            }
            Panel("Speed (last reply)", Modifier.fillMaxWidth()) {
                if (s.hasLast) {
                    Big("%.2f tok/s".format(s.lastTokS))
                    Spacer(Modifier.height(6.dp))
                    Small("%.1f tokens per weight pass · %.1f s per pass".format(s.lastPerPass, s.lastPassSecs))
                    Small("%.0f%% waiting on storage · %.0f%% drafting".format(s.lastIoShare * 100, s.lastDraftShare * 100))
                    Small(if (s.drafter) "DFlash-2 drafter on" else "Drafter off: download it from the chat to speed up replies")
                } else Small("Appears after your next reply.")
                if (s.cpu.isNotEmpty()) { Spacer(Modifier.height(6.dp)); Small("${s.threads} compute threads · ${s.cpu}") }
                when {
                    !npuBundled -> Small(
                        if (s.gpuShare > 0) "Adreno GPU takes %.0f%% of each check · Hexagon NPU not in this build".format(s.gpuShare * 100)
                        else "Hexagon NPU not in this build: CPU/GPU only"
                    )
                    !npuOn -> Small(
                        if (s.gpuShare > 0) "Adreno GPU takes %.0f%% of each check · Hexagon NPU is off".format(s.gpuShare * 100)
                        else "Hexagon NPU is off: CPU/GPU only"
                    )
                    s.npuDisabledReason != null -> Small(
                        if (s.gpuShare > 0) "Hexagon NPU disabled after an error · Adreno GPU takes %.0f%% of each check".format(s.gpuShare * 100)
                        else "Hexagon NPU disabled after an error: it stays on the CPU/GPU for this run"
                    )
                    s.npuShare > 0 -> Small("Hexagon NPU selected for up to %.0f%% of multi-token matmul rows (the CPU takes the rest, one after the other)".format(s.npuShare * 100))
                    s.gpuShare > 0 -> Small("Adreno GPU takes %.0f%% of each check".format(s.gpuShare * 100))
                    else -> Small("NPU/GPU not in use (the speed test turns one on if it helps)")
                }
                if (s.availableGb > 0) Small("%.1f GB RAM free".format(s.availableGb))
            }
            Panel("Hexagon NPU", Modifier.fillMaxWidth()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Big(
                            when {
                                !npuBundled -> "Not in this build"
                                !npuOn -> "Off"
                                s.npuDisabledReason != null -> "Disabled after an error"
                                s.npuShare > 0 -> "Selected · up to %.0f%% of multi-token matmul rows".format(s.npuShare * 100)
                                else -> "Not selected"
                            }
                        )
                        Small(
                            when {
                                !npuBundled ->
                                    "This APK has no QNN HTP libraries (libQnnHtp.so). The engine stays on CPU/GPU. Build with QNN_SDK_ROOT to bundle them."
                                !npuOn ->
                                    "Glint starts the engine with --npu off, so it stays on the Adreno GPU and the CPU."
                                s.npuDisabledReason != null ->
                                    "The engine stopped using the NPU for this run: ${s.npuDisabledReason}. It stays on the GPU or CPU until the engine restarts."
                                s.npuShare > 0 ->
                                    "The engine gives up to this share of each multi-token matmul to the NPU (rounded down to 64-row groups) and keeps the rest on the CPU; the two run one after the other. If the NPU fails, the engine falls back to CPU/GPU and stops trying the NPU for that run."
                                else ->
                                    "Bundled, not selected. Run the speed test: it measures the NPU against the GPU and CPU, turns it on only when the result check passes (max error below 3e-3) and the NPU is faster, and writes the share to glint-tune.json."
                            }
                        )
                    }
                    if (npuBundled) {
                        Switch(checked = npuOn, onCheckedChange = { v ->
                            npuOn = v
                            Prefs.setNpuEnabled(ctx, v)
                            EngineService.restart(ctx)
                        })
                    }
                }
            }
            PhoneSetupPanel(vm)
            Panel("Screen", Modifier.fillMaxWidth()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Big("Keep screen on")
                        Small("Stops your phone dimming and locking while Glint is open.")
                    }
                    Switch(checked = vm.keepScreenOn, onCheckedChange = { vm.setKeepScreen(it) })
                }
            }
            Panel("Privacy", Modifier.fillMaxWidth()) {
                Small("Every token is computed on this phone. The engine only listens on 127.0.0.1 and never connects to the internet.")
            }
        }
    }
}

@Composable
fun Panel(title: String, modifier: Modifier, content: @Composable ColumnScope.() -> Unit) {
    val g = LocalGlint.current
    Column(
        modifier.background(g.surface, RoundedCornerShape(20.dp)).border(0.5.dp, g.hairline, RoundedCornerShape(20.dp)).padding(16.dp)
    ) {
        Text(title.uppercase(), style = MaterialTheme.typography.labelSmall, color = g.muted, letterSpacing = 0.8.sp)
        Spacer(Modifier.height(8.dp))
        content()
    }
}

@Composable fun Big(t: String) = Text(t, fontSize = 22.sp, color = LocalGlint.current.text, style = MaterialTheme.typography.titleMedium)
@Composable fun Small(t: String) = Text(t, style = MaterialTheme.typography.bodyMedium, color = LocalGlint.current.muted)

@Composable
fun Chip(t: String, onClick: () -> Unit) {
    val g = LocalGlint.current
    Text(
        t, style = MaterialTheme.typography.labelSmall, color = g.onBubbleUser,
        modifier = Modifier.clip(CircleShape).background(g.bubbleUser).clickable(onClick = onClick).padding(horizontal = 12.dp, vertical = 7.dp)
    )
}
