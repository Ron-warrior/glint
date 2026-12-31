plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

// Release signing comes from the environment, never from this repository.
// GLINT_KEYSTORE_FILE is the path to a PKCS12 keystore; GLINT_KEYSTORE_PASSWORD
// and GLINT_KEY_PASSWORD are required too, and GLINT_KEY_ALIAS defaults to
// "glint". When those variables are missing the release build type falls back
// to the built-in debug signing config, so local and CI builds still work
// without the key. Never commit a keystore or its passwords.
val releaseKeyStorePath = System.getenv("GLINT_KEYSTORE_FILE")
val releaseKeyStorePassword = System.getenv("GLINT_KEYSTORE_PASSWORD")
val releaseKeyAlias = System.getenv("GLINT_KEY_ALIAS")?.takeIf { it.isNotBlank() } ?: "glint"
val releaseKeyPassword = System.getenv("GLINT_KEY_PASSWORD")
val releaseKeyStoreFile = releaseKeyStorePath?.takeIf { it.isNotBlank() }?.let { rootProject.file(it) }
val hasReleaseKey = releaseKeyStoreFile?.isFile == true &&
    !releaseKeyStorePassword.isNullOrBlank() &&
    !releaseKeyPassword.isNullOrBlank()

android {
    namespace = "ai.glint.app"
    compileSdk = 35
    defaultConfig {
        applicationId = "ai.glint.app"
        minSdk = 29
        targetSdk = 35
        versionCode = 9
        versionName = "0.3.6"
        ndk { abiFilters += listOf("arm64-v8a") }
    }
    signingConfigs {
        if (hasReleaseKey) {
            create("release") {
                storeFile = releaseKeyStoreFile
                storePassword = releaseKeyStorePassword
                keyAlias = releaseKeyAlias
                keyPassword = releaseKeyPassword
            }
        }
    }
    buildTypes {
        release {
            isMinifyEnabled = false
            // Sign with the release key when configured, otherwise use debug.
            signingConfig = if (hasReleaseKey) {
                signingConfigs.getByName("release")
            } else {
                signingConfigs.getByName("debug")
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { compose = true }
    // The Rust engine ships as an executable named libglint.so so Android
    // extracts it to nativeLibraryDir, the one place an app may exec binaries.
    packaging {
        jniLibs {
            useLegacyPackaging = true
            // QNN's Hexagon skeleton carries a signature/CRC; stripping breaks it.
            keepDebugSymbols += "**/libQnnHtpV*Skel.so"
        }
    }
}

dependencies {
    val bom = platform("androidx.compose:compose-bom:2024.12.01")
    implementation(bom)
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
}
