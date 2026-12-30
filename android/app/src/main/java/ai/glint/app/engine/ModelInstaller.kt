package ai.glint.app.engine

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL

/**
 * Installs Muse Glimmer 1.5 straight from Hugging Face into the .glint file,
 * without ever storing Meta's full set of shards: only the tensor byte ranges the
 * engine needs are downloaded (HTTP Range) and written at their final offsets.
 * Every range is recorded when finished, so the install resumes after a drop.
 * Needs about 17 GB free (model, drafter and tokenizer).
 */
class ModelInstaller(private val ctx: Context) {
    data class Progress(val stage: String, val doneBytes: Long = 0, val totalBytes: Long = 0, val error: String? = null)

    private val _p = MutableStateFlow(Progress("idle"))
    val progress: StateFlow<Progress> = _p

    private val repo = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/resolve/main"
    private val drafterRepo = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/resolve/main"

    /** Meta's DFlash-2 drafter (1.75 GB): proposes up to 15 tokens per pass for the big model to verify. */
    private fun installDrafter() {
        if (Paths.drafterReady(ctx)) return
        val dir = Paths.drafter(ctx)
        download("$drafterRepo/config.json", File(dir, "config.json"))
        val f = File(dir, "model.safetensors")
        val total = Paths.DRAFTER_BYTES
        var pos = if (f.exists()) f.length() else 0L
        RandomAccessFile(f, "rw").use { raf ->
            while (pos < total) {
                val end = minOf(total, pos + (64L shl 20))
                val n = rangeStream("$drafterRepo/model.safetensors", pos, end) { buf, n, off ->
                    raf.seek(off); raf.write(buf, 0, n)
                    _p.value = Progress("Downloading the speed drafter", off + n, total)
                }
                pos += n
            }
        }
    }

    suspend fun install() = withContext(Dispatchers.IO) {
        try {
            if (Paths.model(ctx).exists()) {
                installDrafter()
                _p.value = Progress("ready")
                return@withContext
            }
            val meta = Paths.meta(ctx)
            _p.value = Progress("Fetching model card")
            for (f in listOf("config.json", "model.safetensors.index.json")) download("$repo/$f", File(meta, f))
            download("$repo/tokenizer.json", Paths.tokenizer(ctx))
            val idx = JSONObject(File(meta, "model.safetensors.index.json").readText()).getJSONObject("weight_map")
            val shards = sortedSetOf<String>()
            idx.keys().forEach { k -> if (!k.contains("vision")) shards += idx.getString(k) }
            for (s in shards) {
                val hf = File(meta, "$s.header")
                if (hf.exists()) continue
                val lenBytes = range("$repo/$s", 0, 8)
                var n = 0L
                for (i in 7 downTo 0) n = (n shl 8) or (lenBytes[i].toLong() and 0xff)
                hf.writeBytes(range("$repo/$s", 8, 8 + n))
            }
            _p.value = Progress("Planning layout")
            val bin = File(ctx.applicationInfo.nativeLibraryDir, "libglint.so")
            val out = Paths.model(ctx)
            val partial = File(out.path + ".part")
            val proc = ProcessBuilder(bin.path, "fetchplan", meta.path, partial.path).start()
            val plan = proc.inputStream.bufferedReader().readLines().map { JSONObject(it) }
            if (proc.waitFor() != 0) error(proc.errorStream.bufferedReader().readText())

            val doneLog = File(meta, "done.txt")
            val done = if (doneLog.exists()) doneLog.readLines().toHashSet() else hashSetOf()
            val total = plan.sumOf { it.getLong("end") - it.getLong("start") }
            var got = plan.filter { key(it) in done }.sumOf { it.getLong("end") - it.getLong("start") }
            RandomAccessFile(partial, "rw").use { raf ->
                for (c in plan) {
                    val k = key(c)
                    if (k in done) continue
                    val url = "$repo/${c.getString("file")}"
                    val start = c.getLong("start"); val end = c.getLong("end")
                    var pos = start
                    while (pos < end) {
                        val chunkEnd = minOf(end, pos + (64L shl 20))
                        val bytes = rangeStream(url, pos, chunkEnd) { buf, n, offset ->
                            raf.seek(c.getLong("dst") + offset - start)
                            raf.write(buf, 0, n)
                            got += n
                            _p.value = Progress("Downloading Muse Glimmer 1.5", got, total)
                        }
                        pos += bytes
                    }
                    doneLog.appendText("$k\n")
                }
            }
            partial.renameTo(out)
            installDrafter()
            _p.value = Progress("ready", total, total)
        } catch (e: Exception) {
            _p.value = _p.value.copy(error = e.message ?: e.toString())
        }
    }

    private fun key(c: JSONObject) = "${c.getString("file")}:${c.getLong("start")}"

    private fun download(url: String, dst: File) {
        if (dst.exists() && dst.length() > 0) return
        val c = URL(url).openConnection() as HttpURLConnection
        c.instanceFollowRedirects = true
        c.inputStream.use { i -> dst.outputStream().use { o -> i.copyTo(o) } }
    }

    private fun range(url: String, start: Long, end: Long): ByteArray {
        val c = URL(url).openConnection() as HttpURLConnection
        c.setRequestProperty("Range", "bytes=$start-${end - 1}")
        return c.inputStream.use { it.readBytes() }
    }

    /** Streams [start, end) and returns the byte count read. */
    private fun rangeStream(url: String, start: Long, end: Long, sink: (ByteArray, Int, Long) -> Unit): Long {
        val c = URL(url).openConnection() as HttpURLConnection
        c.setRequestProperty("Range", "bytes=$start-${end - 1}")
        c.readTimeout = 60_000
        var off = start
        c.inputStream.use { inp ->
            val buf = ByteArray(1 shl 20)
            while (off < end) {
                val n = inp.read(buf, 0, minOf(buf.size.toLong(), end - off).toInt())
                if (n < 0) break
                sink(buf, n, off)
                off += n
            }
        }
        return off - start
    }
}
