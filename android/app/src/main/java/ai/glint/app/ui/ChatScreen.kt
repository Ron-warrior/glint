@file:OptIn(androidx.compose.foundation.ExperimentalFoundationApi::class)

package ai.glint.app.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.*
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.ExperimentalFoundationApi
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
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontWeight
import kotlinx.coroutines.launch
import java.text.DateFormat
import java.util.Date
import android.content.Intent
import ai.glint.app.ChatViewModel
import ai.glint.app.Msg

@Composable
fun ChatScreen(vm: ChatViewModel, onHome: () -> Unit) {
    val g = LocalGlint.current
    val drawer = rememberDrawerState(DrawerValue.Closed)
    val scope = rememberCoroutineScope()
    ModalNavigationDrawer(
        drawerState = drawer,
        drawerContent = {
            ModalDrawerSheet(drawerContainerColor = g.bg, modifier = Modifier.width(300.dp)) {
                ChatList(vm, onPick = { scope.launch { drawer.close() } }, onHome = { scope.launch { drawer.close() }; onHome() })
            }
        }
    ) {
        ChatBody(vm, onMenu = { scope.launch { drawer.open() } })
    }
}

@Composable
private fun ChatBody(vm: ChatViewModel, onMenu: () -> Unit) {
    val g = LocalGlint.current
    val list = rememberLazyListState()
    val last = vm.messages.lastOrNull()
    LaunchedEffect(vm.messages.size, last?.text?.length, last?.reasoning?.length) {
        if (vm.messages.isNotEmpty()) list.scrollToItem(vm.messages.size - 1, Int.MAX_VALUE)
    }
    Column(Modifier.fillMaxSize().background(g.bg).systemBarsPadding().imePadding()) {
        TopBar(vm, onMenu)
        Box(Modifier.weight(1f)) {
            if (vm.messages.isEmpty()) EmptyState(vm)
            LazyColumn(
                state = list,
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
                modifier = Modifier.fillMaxSize()
            ) {
                if (!vm.drafterInstalled && vm.modelInstalled) item { SpeedPackCard(vm) }
                items(vm.messages, key = { it.id }) { m ->
                    if (m.role == "user") UserBubble(m, vm)
                    else AssistantTurn(m, isLive = m === last && vm.busy, vm)
                }
            }
        }
        Composer(vm)
    }
}

@Composable
private fun ChatList(vm: ChatViewModel, onPick: () -> Unit, onHome: () -> Unit) {
    val g = LocalGlint.current
    var confirm by remember { mutableStateOf<String?>(null) }
    Column(Modifier.fillMaxHeight().systemBarsPadding().padding(vertical = 8.dp)) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            Text("Chats", style = MaterialTheme.typography.titleMedium, color = g.text, modifier = Modifier.weight(1f))
            Chip("New chat") { vm.newChat(); onPick() }
        }
        LazyColumn(Modifier.weight(1f)) {
            items(vm.chats, key = { it.id }) { c ->
                val sel = c.id == vm.chatId
                Column(
                    Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 2.dp).clip(RoundedCornerShape(14.dp))
                        .background(if (sel) g.bubbleAi else g.bg)
                        .combinedClickable(onClick = { vm.openChat(c.id); onPick() }, onLongClick = { confirm = c.id })
                        .padding(horizontal = 12.dp, vertical = 10.dp)
                ) {
                    Text(c.title, color = g.text, maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.bodyLarge)
                    Text(DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT).format(Date(c.updated)),
                        color = g.muted, style = MaterialTheme.typography.labelSmall)
                }
            }
        }
        HorizontalDivider(color = g.hairline, thickness = 0.5.dp)
        Row(
            Modifier.fillMaxWidth().clickable(onClick = onHome).padding(horizontal = 16.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Icon(Icons.Outlined.Home, null, tint = g.text)
            Spacer(Modifier.width(12.dp))
            Text("Home", color = g.text, style = MaterialTheme.typography.bodyLarge)
        }
    }
    confirm?.let { id ->
        AlertDialog(
            onDismissRequest = { confirm = null },
            confirmButton = { TextButton(onClick = { vm.deleteChat(id); confirm = null }) { Text("Delete") } },
            dismissButton = { TextButton(onClick = { confirm = null }) { Text("Cancel") } },
            title = { Text("Delete this chat?") },
            text = { Text("It's removed from this phone for good.") }
        )
    }
}

@Composable
private fun SpeedPackCard(vm: ChatViewModel) {
    val g = LocalGlint.current
    val p by vm.installer.progress.collectAsState()
    Column(
        Modifier.fillMaxWidth().background(g.surface, RoundedCornerShape(16.dp))
            .border(0.5.dp, g.hairline, RoundedCornerShape(16.dp)).padding(14.dp)
    ) {
        Text("Make Glimmer faster", style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.SemiBold, color = g.text)
        Spacer(Modifier.height(4.dp))
        Text("Meta's DFlash-2 drafter (1.75 GB) proposes up to 15 tokens per pass for the 30B model to check in one go, without changing how answers are sampled.",
            style = MaterialTheme.typography.bodyMedium, color = g.muted)
        Spacer(Modifier.height(10.dp))
        when {
            p.error != null -> Chip("Resume download") { vm.installModel() }
            p.totalBytes > 0 && p.stage != "ready" -> {
                LinearProgressIndicator(progress = { p.doneBytes.toFloat() / p.totalBytes }, color = g.accent, trackColor = g.hairline,
                    modifier = Modifier.fillMaxWidth().clip(CircleShape))
                Spacer(Modifier.height(4.dp))
                Text("%.2f of %.2f GB".format(p.doneBytes / 1e9, p.totalBytes / 1e9), color = g.muted, style = MaterialTheme.typography.labelSmall)
            }
            p.stage == "idle" -> Chip("Download") { vm.installModel() }
            else -> Text(p.stage, color = g.muted, style = MaterialTheme.typography.labelSmall)
        }
    }
}

@Composable
private fun TopBar(vm: ChatViewModel, onMenu: () -> Unit) {
    val g = LocalGlint.current
    Row(Modifier.fillMaxWidth().height(56.dp).padding(horizontal = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        IconButton(onClick = onMenu) { Icon(Icons.Outlined.Menu, "Chats", tint = g.text) }
        Column(Modifier.weight(1f), horizontalAlignment = Alignment.CenterHorizontally) {
            Text("Glimmer", style = MaterialTheme.typography.titleMedium, color = g.text)
            val (dot, label) = when (vm.status.state) {
                "ready" -> g.live to ("on-device · ${vm.status.layersInRam}/${vm.status.layersTotal} layers in RAM" + if (vm.status.drafter) " · DFlash-2" else "")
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
        var more by remember { mutableStateOf(false) }
        val ctx = LocalContext.current
        Box {
            IconButton(onClick = { more = true }) { Icon(Icons.Outlined.MoreVert, "More", tint = g.text) }
            DropdownMenu(expanded = more, onDismissRequest = { more = false }) {
                DropdownMenuItem(
                    text = { Text("Share chat") },
                    leadingIcon = { Icon(Icons.Outlined.Share, null) },
                    enabled = vm.messages.isNotEmpty(),
                    onClick = {
                        more = false
                        val text = vm.shareText()
                        if (text.isNotEmpty()) {
                            val send = Intent(Intent.ACTION_SEND).apply {
                                type = "text/plain"
                                putExtra(Intent.EXTRA_TEXT, text)
                            }
                            ctx.startActivity(Intent.createChooser(send, "Share chat"))
                        }
                    }
                )
            }
        }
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
private fun UserBubble(m: Msg, vm: ChatViewModel) {
    val g = LocalGlint.current
    val clip = LocalClipboardManager.current
    val haptic = LocalHapticFeedback.current
    var menu by remember { mutableStateOf(false) }
    val editingThis = vm.editing >= 0 && vm.messages.getOrNull(vm.editing) === m
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
        Box {
            Text(
                m.text, style = MaterialTheme.typography.bodyLarge, color = g.onBubbleUser,
                modifier = Modifier.widthIn(max = 300.dp)
                    .alpha(if (editingThis) 0.5f else 1f)
                    .clip(RoundedCornerShape(20.dp, 20.dp, 6.dp, 20.dp))
                    .background(g.bubbleUser)
                    .combinedClickable(onClick = {}, onLongClick = {
                        haptic.performHapticFeedback(HapticFeedbackType.LongPress); menu = true
                    })
                    .padding(horizontal = 14.dp, vertical = 10.dp)
            )
            DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                DropdownMenuItem(text = { Text("Edit") }, leadingIcon = { Icon(Icons.Outlined.Edit, null) },
                    enabled = !vm.busy, onClick = { menu = false; vm.startEdit(m) })
                DropdownMenuItem(text = { Text("Copy") }, leadingIcon = { Icon(Icons.Outlined.ContentCopy, null) },
                    onClick = { menu = false; clip.setText(AnnotatedString(m.text)) })
            }
        }
    }
}

@Composable
private fun AssistantTurn(m: Msg, isLive: Boolean, vm: ChatViewModel) {
    val g = LocalGlint.current
    val clip = LocalClipboardManager.current
    val haptic = LocalHapticFeedback.current
    var menu by remember { mutableStateOf(false) }
    Column(
        Modifier.fillMaxWidth().combinedClickable(onClick = {}, onLongClick = {
            if (!isLive) { haptic.performHapticFeedback(HapticFeedbackType.LongPress); menu = true }
        }),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
            DropdownMenuItem(text = { Text("Copy") }, leadingIcon = { Icon(Icons.Outlined.ContentCopy, null) },
                onClick = { menu = false; clip.setText(AnnotatedString(m.text)) })
            DropdownMenuItem(text = { Text("Regenerate") }, leadingIcon = { Icon(Icons.Outlined.Refresh, null) },
                enabled = !vm.busy, onClick = { menu = false; vm.regenerate(m) })
        }
        if (isLive && m.text.isEmpty() && m.reasoning.isEmpty()) {
            LiveCard(vm, m)
            TypingIndicator()
        } else if (m.reasoning.isNotEmpty()) {
            ThinkingCard(m, live = isLive && m.text.isEmpty(), vm)
        }
        parseBlocks(m.text).forEach { b ->
            when (b) {
                is Block.Prose -> Row(Modifier.fillMaxWidth()) {
                    Text(
                        renderInline(b.text, g.hairline), style = MaterialTheme.typography.bodyLarge, color = g.text,
                        modifier = Modifier.widthIn(max = 320.dp)
                            .background(g.bubbleAi, RoundedCornerShape(20.dp, 20.dp, 20.dp, 6.dp))
                            .padding(horizontal = 14.dp, vertical = 10.dp)
                    )
                }
                is Block.Code -> CodeCard(b.lang, b.code)
            }
        }
        m.stats?.let { Text(it, style = MaterialTheme.typography.labelSmall, color = g.muted, modifier = Modifier.padding(start = 6.dp)) }
    }
}

/** The live card: what the engine is doing right now. */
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
    val ready = vm.status.state == "ready"
    Column(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 8.dp)) {
        if (vm.editing >= 0) {
            Row(
                Modifier.fillMaxWidth().padding(bottom = 8.dp, start = 4.dp, end = 4.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Icon(Icons.Outlined.Edit, null, tint = g.accent, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(6.dp))
                Text("Editing message · the reply after it will be redone", style = MaterialTheme.typography.labelSmall,
                    color = g.muted, modifier = Modifier.weight(1f))
                Text("Cancel", style = MaterialTheme.typography.labelSmall, color = g.accent,
                    modifier = Modifier.clickable { vm.cancelEdit() }.padding(4.dp))
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.horizontalScroll(rememberScrollState()).padding(bottom = 8.dp, start = 4.dp)) {
            listOf("off" to "Thinking off", "low" to "low", "medium" to "medium", "high" to "high", "xhigh" to "xhigh").forEach { (e, label) ->
                val sel = vm.effort == e
                Text(
                    label, style = MaterialTheme.typography.labelSmall, color = if (sel) g.onBubbleUser else g.muted,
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
                if (vm.composer.isEmpty()) Text(if (ready) "Message Glimmer" else "Glimmer is warming up…", color = g.muted, fontSize = 16.sp)
                BasicTextField(
                    value = vm.composer, onValueChange = { vm.composer = it },
                    textStyle = TextStyle(color = g.text, fontSize = 16.sp, lineHeight = 22.sp),
                    cursorBrush = SolidColor(g.accent), maxLines = 6, modifier = Modifier.fillMaxWidth()
                )
            }
            val canSend = vm.composer.isNotBlank() && ready && !vm.busy
            Box(
                Modifier.size(40.dp).clip(CircleShape)
                    .background(if (vm.busy || canSend) g.bubbleUser else g.hairline)
                    .clickable(enabled = vm.busy || canSend) {
                        if (vm.busy) vm.stop() else { val t = vm.composer; vm.composer = ""; vm.send(t) }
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
