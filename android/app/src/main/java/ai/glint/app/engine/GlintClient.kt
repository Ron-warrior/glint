package ai.glint.app.engine

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

/** Talks to the local engine over its OpenAI-compatible HTTP API. */
object GlintClient {
    private const val BASE = "http://127.0.0.1:${EngineService.PORT}"

    data class Status(
        val state: String,          // offline | loading | ready | error
        val message: String = "",
        val layersInRam: Int = 0,
        val layersTotal: Int = 0,
        val streamedGb: Double = 0.0,
        val budgetGb: Double = 0.0,
        val drafter: Boolean = false,
        val cpu: String = "",
        val threads: Int = 0,
        // last reply's performance
        val lastTokS: Double = 0.0,
        val lastPerPass: Double = 0.0,
        val lastPassSecs: Double = 0.0,
        val lastIoShare: Double = 0.0,
        val lastDraftShare: Double = 0.0,
        val hasLast: Boolean = false,
        // live
        val availableGb: Double = 0.0,
        val swappedGb: Double = 0.0,
        val flashSwapGb: Double = 0.0,
        val gpuShare: Double = 0.0,
        val npuShare: Double = 0.0,
        // set when QNN loaded but a run-time error disabled the NPU (share is 0 then)
        val npuDisabledReason: String? = null,
        // speed test
        val tuneState: String = "",
        val tuneMessage: String = "",
        val tuneText: String = "",
        val tuneNote: String = "",
    )

    sealed interface Chunk {
        data class Prefill(val done: Int, val total: Int) : Chunk
        data class Reasoning(val text: String, val tokS: Double) : Chunk
        data class Content(val text: String, val tokS: Double) : Chunk
        data class Done(val tokens: Int, val tokS: Double, val accepted: Int, val drafted: Int, val perPass: Double) : Chunk
        data class Failed(val error: String) : Chunk
    }

    suspend fun status(): Status = withContext(Dispatchers.IO) {
        try {
            val c = URL("$BASE/v1/status").openConnection() as HttpURLConnection
            c.connectTimeout = 800; c.readTimeout = 2000
            val j = JSONObject(c.inputStream.bufferedReader().readText())
            val plan = j.optJSONObject("plan")
            val last = j.optJSONObject("last")
            val live = j.optJSONObject("live")
            val tune = j.optJSONObject("tune")
            val passes = last?.optInt("passes") ?: 0
            val gen = last?.optDouble("gen_s") ?: 0.0
            Status(
                availableGb = live?.optDouble("available_gb") ?: 0.0,
                swappedGb = live?.optDouble("engine_swapped_gb") ?: 0.0,
                flashSwapGb = live?.optDouble("flash_swap_gb") ?: 0.0,
                gpuShare = live?.optDouble("gpu_share") ?: 0.0,
                npuShare = live?.optDouble("npu_share") ?: 0.0,
                npuDisabledReason = live?.takeIf { !it.isNull("npu_disabled_reason") }
                    ?.optString("npu_disabled_reason")?.takeIf { it.isNotEmpty() },
                tuneState = tune?.optString("state") ?: "",
                tuneMessage = tune?.optString("message") ?: "",
                tuneText = tune?.optString("text") ?: "",
                tuneNote = tune?.optString("note") ?: "",
                drafter = plan?.optBoolean("drafter") ?: false,
                cpu = plan?.optString("cpu") ?: "",
                threads = plan?.optInt("threads") ?: 0,
                hasLast = last != null && passes > 0,
                lastTokS = last?.optDouble("tok_s") ?: 0.0,
                lastPerPass = last?.optDouble("per_pass") ?: 0.0,
                lastPassSecs = if (passes > 0) gen / passes else 0.0,
                lastIoShare = if (gen > 0) (last?.optDouble("io_wait_s") ?: 0.0) / gen else 0.0,
                lastDraftShare = if (gen > 0) (last?.optDouble("draft_s") ?: 0.0) / gen else 0.0,
                state = j.optString("state", "offline"),
                message = j.optString("message", ""),
                layersInRam = plan?.optInt("layers_in_ram") ?: 0,
                layersTotal = plan?.optInt("layers_total") ?: 0,
                streamedGb = plan?.optDouble("streamed_gb_per_pass") ?: 0.0,
                budgetGb = plan?.optDouble("budget_gb") ?: 0.0,
            )
        } catch (e: Exception) {
            Status("offline")
        }
    }

    /** Start the on-device speed test (tunes flash, cores, GPU and NPU, then times a short reply). */
    suspend fun startTune() = withContext(Dispatchers.IO) {
        runCatching {
            val c = URL("$BASE/v1/tune").openConnection() as HttpURLConnection
            c.requestMethod = "POST"; c.doOutput = true
            c.outputStream.close(); c.inputStream.close()
        }
    }

    suspend fun cancel() = withContext(Dispatchers.IO) {
        runCatching {
            val c = URL("$BASE/v1/cancel").openConnection() as HttpURLConnection
            c.requestMethod = "POST"; c.doOutput = true
            c.outputStream.close(); c.inputStream.close()
        }
    }

    suspend fun forget(session: String) = withContext(Dispatchers.IO) {
        runCatching {
            val c = URL("$BASE/v1/forget").openConnection() as HttpURLConnection
            c.requestMethod = "POST"; c.doOutput = true
            c.outputStream.use { it.write(JSONObject().put("session", session).toString().toByteArray()) }
            c.inputStream.close()
        }
    }

    fun chat(messages: List<Triple<String, String, String>>, effort: String, session: String): Flow<Chunk> = callbackFlow {
        val conn = URL("$BASE/v1/chat/completions").openConnection() as HttpURLConnection
        try {
            conn.requestMethod = "POST"
            conn.doOutput = true
            conn.readTimeout = 0
            conn.setRequestProperty("Content-Type", "application/json")
            val body = JSONObject()
                .put("model", "glimmer_1_5")
                .put("stream", true)
                .put("reasoning_effort", effort)
                .put("glint_session", session)
                .put("messages", JSONArray().apply {
                    messages.forEach { (r, c, th) ->
                        val m = JSONObject().put("role", r).put("content", c)
                        // sending the reasoning back lets the engine reuse its cache for this turn
                        if (r == "assistant" && th.isNotEmpty()) m.put("reasoning_content", th)
                        put(m)
                    }
                })
            conn.outputStream.use { it.write(body.toString().toByteArray()) }
            if (conn.responseCode != 200) {
                trySend(Chunk.Failed(conn.errorStream?.bufferedReader()?.readText() ?: "HTTP ${conn.responseCode}"))
            } else {
                conn.inputStream.bufferedReader().useLines { lines ->
                    for (line in lines) {
                        if (!line.startsWith("data: ")) continue
                        val data = line.removePrefix("data: ")
                        if (data == "[DONE]") break
                        val j = JSONObject(data)
                        j.optJSONObject("prefill")?.let {
                            trySend(Chunk.Prefill(it.optInt("done"), it.optInt("total")))
                        }
                        val tokS = j.optJSONObject("glint")?.optDouble("tok_s") ?: 0.0
                        val ch = j.optJSONArray("choices")?.optJSONObject(0)
                        val delta = ch?.optJSONObject("delta")
                        delta?.optString("reasoning_content")?.takeIf { it.isNotEmpty() }?.let {
                            trySend(Chunk.Reasoning(it, tokS))
                        }
                        delta?.optString("content")?.takeIf { it.isNotEmpty() }?.let {
                            trySend(Chunk.Content(it, tokS))
                        }
                        j.optJSONObject("usage")?.let { u ->
                            val g = u.optJSONObject("glint")
                            trySend(Chunk.Done(
                                u.optInt("completion_tokens"), g?.optDouble("tok_s") ?: 0.0,
                                g?.optInt("accepted") ?: 0, g?.optInt("drafted") ?: 0, g?.optDouble("per_pass") ?: 0.0))
                        }
                    }
                }
            }
        } catch (e: Exception) {
            trySend(Chunk.Failed(e.message ?: "connection lost"))
        } finally {
            conn.disconnect()
            close()
        }
        awaitClose { conn.disconnect() }
    }.flowOn(Dispatchers.IO)
}
