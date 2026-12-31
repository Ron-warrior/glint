import java.io.File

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

// Optional Qualcomm AI Engine Direct (QNN) HTP runtime for the Hexagon NPU
// (Poco F6 = Hexagon v73). The libraries are proprietary and not stored in
// this repository. When QNN_SDK_ROOT points at a QNN SDK (Linux, with
// lib/aarch64-android and lib/hexagon-v73/unsigned), Gradle copies the host
// libraries and the Hexagon v73 skeleton into build/qnn-jniLibs/arm64-v8a and
// adds that folder to jniLibs. When QNN_SDK_ROOT is unset the APK builds
// without QNN and the engine stays on CPU/GPU. scripts/stage-qnn.sh copies
// the same files into src/main/jniLibs for scripts/apk-build.sh; when they are
// already there Gradle skips its copy so nothing is packaged twice.
fun isQnnHostDir(dir: File): Boolean = File(dir, "lib/aarch64-android/libQnnHtp.so").isFile

val qnnEnvRoot: File? = System.getenv("QNN_SDK_ROOT")?.takeIf { it.isNotBlank() }?.let { rootProject.file(it) }
// Accept the SDK root itself or a parent that holds one version folder (like scripts/stage-qnn.sh).
val qnnSdkCandidates: List<File> = if (qnnEnvRoot == null || isQnnHostDir(qnnEnvRoot)) emptyList() else
    listOf(File(qnnEnvRoot, "qairt"), qnnEnvRoot).flatMap { parent ->
        parent.listFiles()?.filter { it.isDirectory && isQnnHostDir(it) } ?: emptyList()
    }.distinct()
val qnnSdkRoot: File? = when {
    qnnEnvRoot == null -> null
    isQnnHostDir(qnnEnvRoot) -> qnnEnvRoot
    qnnSdkCandidates.size == 1 -> qnnSdkCandidates[0]
    else -> {
        if (qnnSdkCandidates.size > 1) {
            logger.warn("QNN_SDK_ROOT=$qnnEnvRoot holds several QNN SDK folders (${qnnSdkCandidates.joinToString { it.name }}); set QNN_SDK_ROOT to the version folder; the APK will not include the Hexagon NPU runtime")
        }
        null
    }
}
val qnnHostLibs = listOf(
    "libQnnHtp.so",
    "libQnnHtpPrepare.so",
    "libQnnHtpV73Stub.so",
)
val qnnOptionalHostLibs = listOf(
    "libQnnSystem.so",
    "libQnnHtpNetRunExtensions.so",
)
val qnnHostDir: File? = qnnSdkRoot?.resolve("lib/aarch64-android")
val qnnSkel: File? = qnnSdkRoot?.resolve("lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so")?.takeIf { it.isFile }
val qnnMissing: List<String> = if (qnnSdkRoot == null) emptyList() else {
    val missing = mutableListOf<String>()
    for (lib in qnnHostLibs) if (!File(qnnSdkRoot, "lib/aarch64-android/$lib").isFile) missing += "lib/aarch64-android/$lib"
    if (qnnSkel == null) missing += "lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so"
    missing
}
val qnnSdkUsable: Boolean = qnnSdkRoot != null && qnnMissing.isEmpty()
if (qnnEnvRoot != null && !qnnSdkUsable) {
    if (qnnSdkRoot == null && qnnSdkCandidates.isEmpty()) {
        logger.warn("QNN_SDK_ROOT is set but no lib/aarch64-android/libQnnHtp.so was found under $qnnEnvRoot; the APK will not include the Hexagon NPU runtime")
    } else if (qnnSdkRoot != null) {
        logger.warn("QNN_SDK_ROOT=$qnnSdkRoot is not a complete QNN SDK for Hexagon v73 (missing: ${qnnMissing.joinToString()}); the APK will not include the Hexagon NPU runtime")
    }
}
// The QNN Android host libraries use the NDK C++ runtime. Copy libc++_shared.so from
// the NDK when it can be found (same lookup as scripts/stage-qnn.sh).
val qnnLibcxxShared: File? = run {
    val direct = System.getenv("GLINT_LIBCXX_SHARED")?.takeIf { it.isNotBlank() }?.let { rootProject.file(it) }
    if (direct != null && direct.isFile) return@run direct
    for (name in listOf("ANDROID_NDK_HOME", "ANDROID_NDK_ROOT", "NDK_HOME")) {
        val ndk = System.getenv(name)?.takeIf { it.isNotBlank() } ?: continue
        val found = File(ndk, "toolchains/llvm/prebuilt").listFiles()
            ?.filter { it.isDirectory }
            ?.map { File(it, "sysroot/usr/lib/aarch64-linux-android/libc++_shared.so") }
            ?.firstOrNull { it.isFile }
        if (found != null) return@run found
    }
    null
}
val qnnJniDir: File = layout.buildDirectory.dir("qnn-jniLibs").get().asFile
val qnnAlreadyStaged: Boolean = File(projectDir, "src/main/jniLibs/arm64-v8a/libQnnHtp.so").isFile
val packageQnnFromSdk: Boolean = qnnSdkUsable && !qnnAlreadyStaged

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
    sourceSets {
        getByName("main") {
            // QNN libraries copied from QNN_SDK_ROOT by stageQnnJniLibs.
            if (packageQnnFromSdk) jniLibs.srcDir(qnnJniDir)
        }
    }
}

val stageQnnJniLibs by tasks.registering(Copy::class) {
    description = "Copies the QNN HTP libraries from QNN_SDK_ROOT into build/qnn-jniLibs/arm64-v8a"
    onlyIf { packageQnnFromSdk }
    into(File(qnnJniDir, "arm64-v8a"))
    qnnHostDir?.let { dir ->
        from(dir) {
            include(qnnHostLibs)
            include(qnnOptionalHostLibs)
        }
    }
    qnnSkel?.let { skel -> from(skel.parentFile) { include(skel.name) } }
    qnnLibcxxShared?.let { libcxx -> from(libcxx) }
    doLast {
        val abi = File(qnnJniDir, "arm64-v8a")
        val present = qnnHostLibs.filter { File(abi, it).isFile }
        val optional = qnnOptionalHostLibs.filter { File(abi, it).isFile }
        val extra = listOfNotNull(qnnSkel?.name, "libc++_shared.so".takeIf { File(abi, it).isFile })
        logger.lifecycle("QNN HTP: ${present.size + optional.size} host libraries from $qnnSdkRoot" + if (extra.isEmpty()) "" else " + ${extra.joinToString(" + ")}")
        if (qnnLibcxxShared == null) {
            logger.warn("QNN HTP: libc++_shared.so not found (set ANDROID_NDK_HOME or GLINT_LIBCXX_SHARED); the QNN libraries may fail to load without it")
        }
    }
}

tasks.matching {
    it.name == "preBuild" || it.name == "preDebugBuild" || it.name == "preReleaseBuild" ||
        (it.name.startsWith("merge") && it.name.contains("JniLibFolders"))
}.configureEach { dependsOn(stageQnnJniLibs) }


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
