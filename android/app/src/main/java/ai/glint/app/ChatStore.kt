package ai.glint.app

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/** One saved conversation, persisted as JSON under files/chats/. */
data class ChatMeta(val id: String, val title: String, val updated: Long)

class ChatStore(ctx: Context) {
    private val dir = File(ctx.filesDir, "chats").also { it.mkdirs() }

    fun list(): List<ChatMeta> = dir.listFiles { f -> f.extension == "json" }.orEmpty().mapNotNull { f ->
        runCatching {
            val j = JSONObject(f.readText())
            ChatMeta(j.getString("id"), j.optString("title", "New chat"), j.optLong("updated"))
        }.getOrNull()
    }.sortedByDescending { it.updated }

    fun load(id: String): List<Msg> {
        val f = File(dir, "$id.json")
        if (!f.exists()) return emptyList()
        return runCatching {
            val arr = JSONObject(f.readText()).getJSONArray("messages")
            (0 until arr.length()).map { i ->
                val m = arr.getJSONObject(i)
                Msg(m.getString("role"), m.optString("text")).also {
                    it.reasoning = m.optString("reasoning")
                    it.thinkingSecs = m.optDouble("thinking_secs", 0.0)
                    it.stats = m.optString("stats").ifEmpty { null }
                }
            }
        }.getOrDefault(emptyList())
    }

    fun save(id: String, messages: List<Msg>) {
        if (messages.isEmpty()) return
        val title = messages.firstOrNull { it.role == "user" }?.text?.lineSequence()?.firstOrNull()?.take(60) ?: "New chat"
        val arr = JSONArray()
        messages.forEach { m ->
            arr.put(JSONObject().put("role", m.role).put("text", m.text).put("reasoning", m.reasoning)
                .put("thinking_secs", m.thinkingSecs).put("stats", m.stats ?: ""))
        }
        val j = JSONObject().put("id", id).put("title", title).put("updated", System.currentTimeMillis()).put("messages", arr)
        val tmp = File(dir, "$id.json.tmp")
        tmp.writeText(j.toString())
        tmp.renameTo(File(dir, "$id.json"))
    }

    fun delete(id: String) {
        File(dir, "$id.json").delete()
    }

    companion object {
        fun newId() = "c" + System.currentTimeMillis().toString(36)

        /**
         * The chat as plain Markdown, for the Android share sheet.
         *
         * The reasoning text and the stats line stay out: they are engine detail,
         * and a sent chat should read like the conversation the user had.
         */
        fun toMarkdown(messages: List<Msg>): String {
            val title = messages.firstOrNull { it.role == "user" }?.text
                ?.lineSequence()?.firstOrNull()?.take(60) ?: "Glint chat"
            val body = messages.mapNotNull { m ->
                val text = m.text.trim()
                if (text.isEmpty()) null else if (m.role == "user") "**You**\n$text" else "**Glint**\n$text"
            }.joinToString("\n\n")
            return if (body.isEmpty()) "" else "# $title\n\n$body\n"
        }
    }
}
