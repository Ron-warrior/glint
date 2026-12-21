package ai.glint.app.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

/** A calm, warm, texting-thread palette in the spirit of Hark. */
data class GlintColors(
    val bg: Color,
    val surface: Color,      // cards
    val bubbleUser: Color,
    val onBubbleUser: Color,
    val bubbleAi: Color,
    val text: Color,
    val muted: Color,
    val hairline: Color,
    val accent: Color,
    val live: Color,
)

val Light = GlintColors(
    bg = Color(0xFFFAF8F5), surface = Color(0xFFFFFFFF), bubbleUser = Color(0xFF1C1B1A),
    onBubbleUser = Color(0xFFF7F4EF), bubbleAi = Color(0xFFF0ECE6), text = Color(0xFF1C1B1A),
    muted = Color(0xFF8A857E), hairline = Color(0xFFE6E1DA), accent = Color(0xFFD9774B), live = Color(0xFF3F8F6B),
)
val Dark = GlintColors(
    bg = Color(0xFF121110), surface = Color(0xFF1D1C1A), bubbleUser = Color(0xFFF1ECE4),
    onBubbleUser = Color(0xFF1C1B1A), bubbleAi = Color(0xFF242320), text = Color(0xFFF1ECE4),
    muted = Color(0xFF8F8A83), hairline = Color(0xFF2E2C29), accent = Color(0xFFE58A5F), live = Color(0xFF5FB58D),
)

val LocalGlint = staticCompositionLocalOf { Light }

@Composable
fun GlintTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    val g = if (dark) Dark else Light
    val scheme = if (dark) darkColorScheme(background = g.bg, surface = g.surface, primary = g.accent)
    else lightColorScheme(background = g.bg, surface = g.surface, primary = g.accent)
    val type = Typography(
        bodyLarge = TextStyle(fontSize = 16.sp, lineHeight = 23.sp, fontFamily = FontFamily.SansSerif),
        bodyMedium = TextStyle(fontSize = 14.sp, lineHeight = 20.sp),
        titleMedium = TextStyle(fontSize = 17.sp, fontWeight = FontWeight.SemiBold),
        labelSmall = TextStyle(fontSize = 12.sp, lineHeight = 16.sp),
    )
    androidx.compose.runtime.CompositionLocalProvider(LocalGlint provides g) {
        MaterialTheme(colorScheme = scheme, typography = type, content = content)
    }
}
