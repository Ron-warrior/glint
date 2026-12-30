package ai.glint.app

import android.Manifest
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import ai.glint.app.ui.*

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        if (android.os.Build.VERSION.SDK_INT >= 33) requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 1)
        setContent {
            GlintTheme {
                val vm: ChatViewModel = viewModel()
                // keep the screen awake while Glint is open (answers can take a while)
                val view = androidx.compose.ui.platform.LocalView.current
                DisposableEffect(vm.keepScreenOn) {
                    view.keepScreenOn = vm.keepScreenOn
                    onDispose { view.keepScreenOn = false }
                }
                var home by remember { mutableStateOf(false) }
                BackHandler(enabled = home) { home = false }
                when {
                    !vm.modelInstalled -> SetupScreen(vm)
                    home -> HomeScreen(vm) { home = false }
                    else -> ChatScreen(vm) { home = true }
                }
            }
        }
    }
}

@Composable
fun SetupScreen(vm: ChatViewModel) {
    val g = LocalGlint.current
    val p by vm.installer.progress.collectAsStateWithLifecycle()
    Column(
        Modifier.fillMaxSize().background(g.bg).systemBarsPadding().padding(28.dp),
        verticalArrangement = Arrangement.Center
    ) {
        Text("✦", fontSize = 40.sp, color = g.accent)
        Spacer(Modifier.height(16.dp))
        Text("Put a 30B mind on your phone.", style = MaterialTheme.typography.titleMedium, fontSize = 24.sp, color = g.text)
        Spacer(Modifier.height(10.dp))
        Text(
            "Glint downloads Meta's Muse Glimmer 1.5 INT4 weights (about 14.4 GB) plus the 1.75 GB DFlash-2 drafter, and runs them with no cloud at all. Use Wi-Fi and keep about 17 GB free.",
            style = MaterialTheme.typography.bodyLarge, color = g.muted
        )
        Spacer(Modifier.height(24.dp))
        when {
            p.error != null -> {
                Text("Download paused: ${p.error}", color = g.accent, style = MaterialTheme.typography.bodyMedium)
                Spacer(Modifier.height(12.dp)); Chip("Resume") { vm.installModel() }
            }
            p.stage == "idle" -> Chip("Download Muse Glimmer 1.5") { vm.installModel() }
            else -> {
                Text(p.stage, color = g.text, style = MaterialTheme.typography.bodyMedium)
                if (p.totalBytes > 0) {
                    Spacer(Modifier.height(10.dp))
                    LinearProgressIndicator(
                        progress = { p.doneBytes.toFloat() / p.totalBytes }, color = g.accent, trackColor = g.hairline,
                        modifier = Modifier.fillMaxWidth().clip(CircleShape)
                    )
                    Spacer(Modifier.height(6.dp))
                    Text("%.2f of %.2f GB".format(p.doneBytes / 1e9, p.totalBytes / 1e9), color = g.muted, style = MaterialTheme.typography.labelSmall)
                }
            }
        }
    }
}
