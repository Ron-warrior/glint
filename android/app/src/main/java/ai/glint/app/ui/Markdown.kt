package ai.glint.app.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/** Splits model output into prose blocks and fenced code blocks. */
sealed interface Block {
    data class Prose(val text: String) : Block
    data class Code(val lang: String, val code: String) : Block
}

fun parseBlocks(src: String): List<Block> {
    val out = mutableListOf<Block>()
    val lines = src.split("\n")
    val prose = StringBuilder()
    var i = 0
    while (i < lines.size) {
        val l = lines[i]
        if (l.trimStart().startsWith("```")) {
            if (prose.isNotBlank()) out += Block.Prose(prose.toString().trim('\n'))
            prose.clear()
            val lang = l.trim().removePrefix("```").trim()
            val code = StringBuilder()
            i++
            while (i < lines.size && !lines[i].trimStart().startsWith("```")) {
                code.append(lines[i]).append('\n'); i++
            }
            out += Block.Code(lang, code.toString().trimEnd('\n'))
            i++
            continue
        }
        prose.append(l).append('\n')
        i++
    }
    if (prose.isNotBlank()) out += Block.Prose(prose.toString().trim('\n'))
    return out
}

/** Inline markdown: **bold**, *italic*, `code`, headings and bullets. */
fun renderInline(text: String, codeBg: androidx.compose.ui.graphics.Color): AnnotatedString = buildAnnotatedString {
    text.split("\n").forEachIndexed { li, raw ->
        if (li > 0) append("\n")
        var line = raw
        var heading = false
        if (line.startsWith("#")) { line = line.trimStart('#').trim(); heading = true }
        if (line.trimStart().startsWith("- ") || line.trimStart().startsWith("* ")) {
            val indent = line.length - line.trimStart().length
            line = " ".repeat(indent) + "•  " + line.trimStart().substring(2)
        }
        if (heading) pushStyle(SpanStyle(fontWeight = FontWeight.SemiBold, fontSize = 17.sp))
        var j = 0
        while (j < line.length) {
            when {
                line.startsWith("**", j) && line.indexOf("**", j + 2) > 0 -> {
                    val e = line.indexOf("**", j + 2)
                    withStyle(SpanStyle(fontWeight = FontWeight.SemiBold)) { append(line.substring(j + 2, e)) }
                    j = e + 2
                }
                line[j] == '`' && line.indexOf('`', j + 1) > 0 -> {
                    val e = line.indexOf('`', j + 1)
                    withStyle(SpanStyle(fontFamily = FontFamily.Monospace, background = codeBg, fontSize = 14.sp)) {
                        append(line.substring(j + 1, e))
                    }
                    j = e + 1
                }
                line[j] == '*' && j + 1 < line.length && line[j + 1] != ' ' && line.indexOf('*', j + 1) > 0 -> {
                    val e = line.indexOf('*', j + 1)
                    withStyle(SpanStyle(fontStyle = FontStyle.Italic)) { append(line.substring(j + 1, e)) }
                    j = e + 1
                }
                else -> { append(line[j]); j++ }
            }
        }
        if (heading) pop()
    }
}

/** A code card, like Hark's code card: titled, scrollable, one-tap copy. */
@Composable
fun CodeCard(lang: String, code: String) {
    val g = LocalGlint.current
    val clip = LocalClipboardManager.current
    Column(
        Modifier.fillMaxWidth().background(g.surface, RoundedCornerShape(16.dp))
            .padding(top = 4.dp, bottom = 12.dp)
    ) {
        Row(Modifier.fillMaxWidth().padding(start = 14.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(lang.ifEmpty { "code" }, style = MaterialTheme.typography.labelSmall, color = g.muted, modifier = Modifier.weight(1f))
            IconButton(onClick = { clip.setText(AnnotatedString(code)) }) {
                Icon(Icons.Outlined.ContentCopy, "Copy", tint = g.muted, modifier = Modifier.size(18.dp))
            }
        }
        SelectionContainer {
            Text(
                code, fontFamily = FontFamily.Monospace, fontSize = 13.sp, lineHeight = 19.sp, color = g.text,
                modifier = Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 14.dp)
            )
        }
    }
}
