package ai.glint.app.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.*
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.*
import androidx.compose.material.icons.rounded.ArrowUpward
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import ai.glint.app.ChatViewModel
import ai.glint.app.Msg

@Composable
fun ChatScreen(vm: ChatViewModel, onHome: () -> Unit) {
    val g = LocalGlint.current
    val list = rememberLazyListState()
    val last = vm.messages.lastOrNull()
    LaunchedEffect(vm.messages.size, last?.text?.length, last?.reasoning?.length) {
        if (vm.messages.isNotEmpty()) list.scrollToItem(vm.messages.size - 1, Int.MAX_VALUE)
    }
    Column(Modifier.fillMaxSize().background(g.bg).systemBarsPadding().imePadding()) {
        TopBar(vm, onHome)
        Box(Modifier.weight(1f)) {
            if (vm.messages.isEmpty()) EmptyState(vm)
            LazyColumn(
                state = list,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
                modifier = Modifier.fillMaxSize()
            ) {
                items(vm.messages, key = { it.id }) { m ->
                    if (m.role == "user") UserBubble(m.text)
                    else AssistantTurn(m, isLive = m === last && vm.busy, vm)
                }
            }
        }
        Composer(vm)
    }
}

@Composable
private fun TopBar(vm: ChatViewModel, onHome: () -> Unit) {
    val g = LocalGlint.current
    Row(Modifier.fillMaxWidth().height(56.dp).padding(horizontal = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        IconButton(onClick = onHome) { Icon(Icons.Outlined.Home, "Home", tint = g.text) }
        Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
            Text("Glimmer", style = MaterialTheme.typography.titleMedium, color = g.text)
            val (dot, label) = when (vm.status.state) {
                "ready" -> g.live to "on-device · ${vm.status.layersInRam}/${vm.status.layersTotal} layers in RAM"
                "loading" -> g.accent to "warming up…"
                "error" -> g.accent to "engine error"
                else -> g.muted to "offline"
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(6.dp).background(dot, CircleShape))
                Spacer(Modifier.width(5.dp))
                Text(label, style = MaterialTheme.typography.labelSmall, color = g.muted)
            }
        }
        IconButton(onClick = { vm.newChat() }) { Icon(Icons.Outlined.EditNote, "New chat", tint = g.text) }
    }
    HorizontalDivider(color = g.hairline, thickness = 0.5.dp)
}

@Composable
private fun EmptyState(vm: ChatViewModel) {
    val g = LocalGlint.current
    Column(Modifier.fillMaxSize().padding(32.dp), verticalArrangement = Arrangement.Center, horizontalAlignment = Alignment.CenterHorizontally) {
        Text("✦", fontSize = 34.sp, color = g.accent)
        Spacer(Modifier.height(10.dp))
        Text("What's on your mind?", style = MaterialTheme.typography.titleMedium, color = g.text)
        Spacer(Modifier.height(6.dp))
        Text(
            "Muse Glimmer 1.5 · 30B, running entirely on this phone.",
            style = MaterialTheme.typography.bodyMedium, color = g.muted
        )
    }
}

@Composable
private fun UserBubble(text: String) {
    val g = LocalGlint.current
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
        SelectionContainer {
            Text(
                text, style = MaterialTheme.typography.bodyLarge, color = g.onBubbleUser,
                modifier = Modifier.widthIn(max = 300.dp)
                    .background(g.bubbleUser, RoundedCornerShape(20.dp, 20.dp, 6.dp, 20.dp))
                    .padding(horizontal = 14.dp, vertical = 10.dp)
            )
        }
    }
}

@Composable
private fun AssistantTurn(m: Msg, isLive: Boolean, vm: ChatViewModel) {
    val g = LocalGlint.current
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        if (isLive && m.text.isEmpty() && m.reasoning.isEmpty()) {
            LiveCard(vm, m)
            TypingIndicator()
        } else if (m.reasoning.isNotEmpty()) {
            ThinkingCard(m, live = isLive && m.text.isEmpty(), vm)
        }
        parseBlocks(m.text).forEach { b ->
            when (b) {
                is Block.Prose -> Row(Modifier.fillMaxWidth()) {
                    SelectionContainer {
                        Text(
                            renderInline(b.text, g.hairline), style = MaterialTheme.typography.bodyLarge, color = g.text,
                            modifier = Modifier.widthIn(max = 320.dp)
                                .background(g.bubbleAi, RoundedCornerShape(20.dp, 20.dp, 20.dp, 6.dp))
                                .padding(horizontal = 14.dp, vertical = 10.dp)
                        )
                    }
                }
                is Block.Code -> CodeCard(b.lang, b.code)
            }
        }
        m.stats?.let { Text(it, style = MaterialTheme.typography.labelSmall, color = g.muted, modifier = Modifier.padding(start = 6.dp)) }
    }
}

/** The live card: what the engine is doing right now (Hark's watchable-work card). */
@Composable
private fun LiveCard(vm: ChatViewModel, m: Msg) {
    val g = LocalGlint.current
    val l = vm.live
    val label = when {
        l.prefillTotal > 0 && l.prefillDone < l.prefillTotal -> "Reading ${l.prefillDone} of ${l.prefillTotal} tokens"
        else -> "Streaming the model from storage"
    }
    Column(
        Modifier.fillMaxWidth(0.86f).background(g.surface, RoundedCornerShape(16.dp))
            .border(0.5.dp, g.hairline, RoundedCornerShape(16.dp)).padding(14.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            PulseDot()
            Spacer(Modifier.width(8.dp))
            Text(label, style = MaterialTheme.typography.bodyMedium, color = g.text)
        }
        if (l.prefillTotal > 0) {
            Spacer(Modifier.height(10.dp))
            LinearProgressIndicator(
                progress = { (l.prefillDone.toFloat() / l.prefillTotal).coerceIn(0f, 1f) },
                color = g.accent, trackColor = g.hairline, modifier = Modifier.fillMaxWidth().clip(CircleShape)
            )
        }
    }
}

@Composable
private fun ThinkingCard(m: Msg, live: Boolean, vm: ChatViewModel) {
    val g = LocalGlint.current
    var open by remember { mutableStateOf(false) }
    Column(
        Modifier.fillMaxWidth(0.92f).background(g.surface, RoundedCornerShape(16.dp))
            .border(0.5.dp, g.hairline, RoundedCornerShape(16.dp))
            .clickable { open = !open }.padding(14.dp).animateContentSize()
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            if (live) PulseDot() else Icon(Icons.Outlined.Psychology, null, tint = g.muted, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(8.dp))
            val title = if (live) "Thinking · %.1f tok/s".format(vm.live.tokS)
            else "Thought for %.0fs".format(m.thinkingSecs.coerceAtLeast(1.0))
            Text(title, style = MaterialTheme.typography.bodyMedium, color = g.text, modifier = Modifier.weight(1f))
            Icon(if (open) Icons.Outlined.ExpandLess else Icons.Outlined.ExpandMore, null, tint = g.muted)
        }
        val preview = if (open) m.reasoning else m.reasoning.takeLast(160)
        if (open || live) {
            Spacer(Modifier.height(8.dp))
            Text(
                preview.trim(), style = MaterialTheme.typography.bodyMedium, color = g.muted,
                maxLines = if (open) Int.MAX_VALUE else 3, overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun PulseDot() {
    val g = LocalGlint.current
    val t = rememberInfiniteTransition(label = "pulse")
    val a by t.animateFloat(0.3f, 1f, infiniteRepeatable(tween(700), RepeatMode.Reverse), label = "a")
    Box(Modifier.size(8.dp).alpha(a).background(g.live, CircleShape))
}

@Composable
private fun TypingIndicator() {
    val g = LocalGlint.current
    val t = rememberInfiniteTransition(label = "typing")
    Row(
        Modifier.background(g.bubbleAi, RoundedCornerShape(20.dp, 20.dp, 20.dp, 6.dp)).padding(horizontal = 16.dp, vertical = 14.dp),
        horizontalArrangement = Arrangement.spacedBy(5.dp)
    ) {
        repeat(3) { i ->
            val a by t.animateFloat(
                0.25f, 1f,
                infiniteRepeatable(tween(500, delayMillis = i * 160), RepeatMode.Reverse), label = "d$i"
            )
            Box(Modifier.size(7.dp).alpha(a).background(g.muted, CircleShape))
        }
    }
}

@Composable
private fun Composer(vm: ChatViewModel) {
    val g = LocalGlint.current
    var text by remember { mutableStateOf("") }
    val ready = vm.status.state == "ready"
    Column(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 8.dp)) {
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.padding(bottom = 8.dp, start = 4.dp)) {
            listOf("low", "medium", "high", "xhigh").forEach { e ->
                val sel = vm.effort == e
                Text(
                    e, style = MaterialTheme.typography.labelSmall, color = if (sel) g.onBubbleUser else g.muted,
                    modifier = Modifier.clip(CircleShape).background(if (sel) g.bubbleUser else g.surface)
                        .border(0.5.dp, g.hairline, CircleShape).clickable { vm.setEffortLevel(e) }
                        .padding(horizontal = 10.dp, vertical = 5.dp)
                )
            }
        }
        Row(
            Modifier.fillMaxWidth().background(g.surface, RoundedCornerShape(26.dp))
                .border(0.5.dp, g.hairline, RoundedCornerShape(26.dp)).padding(start = 18.dp, end = 6.dp, top = 6.dp, bottom = 6.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Box(Modifier.weight(1f).padding(vertical = 8.dp)) {
                if (text.isEmpty()) Text(if (ready) "Message Glimmer" else "Glimmer is warming up…", color = g.muted, fontSize = 16.sp)
                BasicTextField(
                    value = text, onValueChange = { text = it },
                    textStyle = TextStyle(color = g.text, fontSize = 16.sp, lineHeight = 22.sp),
                    cursorBrush = SolidColor(g.accent), maxLines = 6, modifier = Modifier.fillMaxWidth()
                )
            }
            val canSend = text.isNotBlank() && ready && !vm.busy
            Box(
                Modifier.size(40.dp).clip(CircleShape)
                    .background(if (vm.busy || canSend) g.bubbleUser else g.hairline)
                    .clickable(enabled = vm.busy || canSend) {
                        if (vm.busy) vm.stop() else { vm.send(text); text = "" }
                    },
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    if (vm.busy) Icons.Rounded.Stop else Icons.Rounded.ArrowUpward,
                    if (vm.busy) "Stop" else "Send", tint = g.onBubbleUser, modifier = Modifier.size(22.dp)
                )
            }
        }
    }
}
