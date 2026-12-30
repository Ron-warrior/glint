package ai.glint.app

import android.app.Application
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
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
    private val store = ChatStore(app)
    val messages = mutableStateListOf<Msg>()
    val chats = mutableStateListOf<ChatMeta>()
    var chatId by mutableStateOf(ChatStore.newId())
    val live = Live()
    var status by mutableStateOf(GlintClient.Status("offline"))
    var effort by mutableStateOf(Prefs.effort(app))
    val installer = ModelInstaller(app)
    var modelInstalled by mutableStateOf(Paths.model(app).exists())
    var drafterInstalled by mutableStateOf(Paths.drafterReady(app))
    /** index of the user message being edited, or -1 */
    var editing by mutableStateOf(-1)
    var composer by mutableStateOf("")
    var keepScreenOn by mutableStateOf(Prefs.keepScreenOn(app))
    private var job: Job? = null

    init {
        if (modelInstalled) EngineService.start(app)
        refreshChats()
        viewModelScope.launch {
            while (true) {
                status = GlintClient.status()
                delay(if (status.state == "ready") 3000 else 700)
            }
        }
    }

    private fun refreshChats() {
        chats.clear(); chats.addAll(store.list())
    }

    private fun persist() {
        store.save(chatId, messages.toList())
        refreshChats()
    }

    fun installModel() {
        viewModelScope.launch {
            installer.install()
            modelInstalled = Paths.model(getApplication()).exists()
            drafterInstalled = Paths.drafterReady(getApplication())
            if (modelInstalled) EngineService.restart(getApplication())
        }
    }

    fun setKeepScreen(v: Boolean) {
        keepScreenOn = v
        Prefs.setKeepScreenOn(getApplication(), v)
    }

    fun setEffortLevel(e: String) {
        effort = e
        Prefs.setEffort(getApplication(), e)
    }

    val busy get() = live.phase != "idle"

    fun send(text: String) {
        if (text.isBlank() || busy) return
        if (editing >= 0) {
            // replace the edited message and everything after it
            while (messages.size > editing) messages.removeAt(messages.size - 1)
            editing = -1
        }
        messages += Msg("user", text.trim())
        generate()
    }

    /** Re-run the reply to the last user message. */
    fun regenerate(m: Msg) {
        if (busy) return
        val i = messages.indexOf(m)
        if (i <= 0) return
        while (messages.size > i) messages.removeAt(messages.size - 1)
        generate()
    }

    fun startEdit(m: Msg) {
        if (busy) return
        editing = messages.indexOf(m)
        composer = m.text
    }

    fun cancelEdit() {
        editing = -1
        composer = ""
    }

    private fun generate() {
        val reply = Msg("assistant")
        val history = messages.map { Triple(it.role, it.text, it.reasoning) }
        messages += reply
        val convo = messages.toList()
        persist()
        live.phase = "reading"; live.prefillDone = 0; live.prefillTotal = 0
        live.startedAt = System.currentTimeMillis()
        val session = chatId
        job = viewModelScope.launch {
            var thinkStart = 0L
            GlintClient.chat(history, effort, session).collect { c ->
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
                        reply.stats = "%d tokens · %.2f tok/s · %.1f per pass".format(c.tokens, c.tokS, c.perPass)
                    }
                    is Chunk.Failed -> if (reply.text.isEmpty()) reply.text = "I couldn't reach the engine: ${c.error}"
                }
            }
            live.phase = "idle"
            store.save(session, convo)
            refreshChats()
        }
    }

    fun stop() {
        viewModelScope.launch { GlintClient.cancel() }
    }

    /** The current chat as Markdown for the share sheet; empty when there is nothing to share. */
    fun shareText(): String = ChatStore.toMarkdown(messages)

    fun newChat() {
        if (busy) stop()
        if (messages.isNotEmpty()) persist()
        messages.clear()
        editing = -1
        composer = ""
        chatId = ChatStore.newId()
    }

    fun openChat(id: String) {
        if (id == chatId) return
        if (busy) stop()
        if (messages.isNotEmpty()) persist()
        messages.clear()
        messages.addAll(store.load(id))
        editing = -1
        composer = ""
        chatId = id
    }

    fun deleteChat(id: String) {
        store.delete(id)
        viewModelScope.launch { GlintClient.forget(id) }
        if (id == chatId) {
            messages.clear()
            chatId = ChatStore.newId()
        }
        refreshChats()
    }
}
