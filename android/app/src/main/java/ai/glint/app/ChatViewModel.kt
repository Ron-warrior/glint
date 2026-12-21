package ai.glint.app

import android.app.Application
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.mutableStateOf
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import ai.glint.app.engine.EngineService
import ai.glint.app.engine.GlintClient
import ai.glint.app.engine.GlintClient.Chunk
import ai.glint.app.engine.ModelInstaller
import ai.glint.app.engine.Paths
import ai.glint.app.engine.Prefs
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

class Msg(val role: String, text: String = "") {
    val id = System.nanoTime()
    var text by mutableStateOf(text)
    var reasoning by mutableStateOf("")
    var thinkingSecs by mutableStateOf(0.0)
    var stats by mutableStateOf<String?>(null)
}


/** Live state of the turn in progress, shown as the "live card". */
class Live {
    var phase by mutableStateOf("idle")     // idle | reading | thinking | writing
    var prefillDone by mutableStateOf(0)
    var prefillTotal by mutableStateOf(0)
    var tokS by mutableStateOf(0.0)
    var startedAt by mutableStateOf(0L)
}

class ChatViewModel(app: Application) : AndroidViewModel(app) {
    val messages = mutableStateListOf<Msg>()
    val live = Live()
    var status by mutableStateOf(GlintClient.Status("offline"))
    var effort by mutableStateOf(Prefs.effort(app))
    val installer = ModelInstaller(app)
    var modelInstalled by mutableStateOf(Paths.model(app).exists())
    private var job: Job? = null

    init {
        if (modelInstalled) EngineService.start(app)
        viewModelScope.launch {
            while (true) {
                status = GlintClient.status()
                delay(if (status.state == "ready") 3000 else 700)
            }
        }
    }

    fun installModel() {
        viewModelScope.launch {
            installer.install()
            if (Paths.model(getApplication()).exists()) {
                modelInstalled = true
                EngineService.start(getApplication())
            }
        }
    }

    fun setEffortLevel(e: String) {
        effort = e
        Prefs.setEffort(getApplication(), e)
    }

    val busy get() = live.phase != "idle"

    fun send(text: String) {
        if (text.isBlank() || busy) return
        messages += Msg("user", text.trim())
        val reply = Msg("assistant")
        val history = messages.map { it.role to it.text }
        messages += reply
        live.phase = "reading"; live.prefillDone = 0; live.prefillTotal = 0
        live.startedAt = System.currentTimeMillis()
        job = viewModelScope.launch {
            var thinkStart = 0L
            GlintClient.chat(history, effort).collect { c ->
                when (c) {
                    is Chunk.Prefill -> { live.prefillDone = c.done; live.prefillTotal = c.total }
                    is Chunk.Reasoning -> {
                        if (live.phase != "thinking") { live.phase = "thinking"; thinkStart = System.currentTimeMillis() }
                        reply.reasoning += c.text; live.tokS = c.tokS
                    }
                    is Chunk.Content -> {
                        if (live.phase == "thinking") reply.thinkingSecs = (System.currentTimeMillis() - thinkStart) / 1000.0
                        live.phase = "writing"; reply.text += c.text; live.tokS = c.tokS
                    }
                    is Chunk.Done -> {
                        reply.stats = "%d tokens · %.2f tok/s · %d/%d drafted kept".format(c.tokens, c.tokS, c.accepted, c.drafted)
                    }
                    is Chunk.Failed -> reply.text += if (reply.text.isEmpty()) "I couldn't reach the engine: ${c.error}" else ""
                }
            }
            live.phase = "idle"
        }
    }

    fun stop() {
        viewModelScope.launch { GlintClient.cancel() }
    }

    fun newChat() {
        if (busy) stop()
        messages.clear()
    }
}
