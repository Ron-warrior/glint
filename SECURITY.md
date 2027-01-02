# Security policy

## Reporting a vulnerability

Please report security issues privately through GitHub's
[private vulnerability reporting](https://github.com/Ron-warrior/glint/security/advisories/new)
rather than in a public issue. Include the affected version, steps to reproduce
and what an attacker gains.

## Supported versions

Only the latest release receives fixes. v0.3.5 is the first release signed with
the new release key; v0.3.6 and later keep the same key.

## Release signing key

### Current key (v0.3.5 and later)

Release APKs from v0.3.5 on are signed with a new RSA 4096-bit key (alias
`glint`; self-signed certificate `CN=Glint, OU=Android, O=Glint, C=US`, valid
2026-12-30 to 2056-12-22, SHA-256 fingerprint
`9A:06:30:2F:72:0B:AA:40:F7:A7:F5:54:B9:D1:16:90:17:8B:C9:18:2B:1B:56:F9:2E:19:54:A1:91:8F:3A:33`).

This key lives only in GitHub Actions repository secrets on `Ron-warrior/glint`.
The keystore and its passwords are not in this repository and not in its git
history:

| Secret | Contents |
| --- | --- |
| `GLINT_KEYSTORE_BASE64` | Base64-encoded PKCS12 keystore |
| `GLINT_KEYSTORE_PASSWORD` | Keystore password |
| `GLINT_KEY_ALIAS` | Key alias (`glint`) |
| `GLINT_KEY_PASSWORD` | Key password |

CI decodes `GLINT_KEYSTORE_BASE64` to a temporary file on the runner, outside
the repository, and exports the four values as environment variables
(`GLINT_KEYSTORE_FILE`, `GLINT_KEYSTORE_PASSWORD`, `GLINT_KEY_ALIAS`,
`GLINT_KEY_PASSWORD`) for `scripts/apk-build.sh` and Gradle. It verifies the APK
with `apksigner verify --print-certs` before uploading it. The keystore is never
put in the repository, workflow artifacts or release assets. CI uses
`signing: required`: when these secrets are missing, the APK job fails instead
of producing a debug-signed build. Local builds without the variables fall back
to debug signing; those APKs are not release builds. To sign a local release
build, export the same variables (`GLINT_KEY_ALIAS` is optional and
defaults to `glint`) and run
`scripts/apk-build.sh --app glint --mode release --rust-bin glint --api 29`
(or pass `--engine <path>` with a prebuilt bionic engine).

To check the certificate of a downloaded APK:

```sh
apksigner verify --print-certs glint-0.3.6.apk
# v0.3.5 and earlier were named glint-<version>-release.apk.
# The certificate SHA-256 digest must match the fingerprint above.
```

### Key rotation and loss

Android accepts an update only when it is signed with the same certificate as
the installed app. A new signing key therefore always breaks in-place updates:
users must uninstall the old app first (which deletes the app's private data,
including model files the app downloaded) or the project must change the
application ID.

If the key is compromised, lost or must be replaced:

1. Generate a new RSA 4096-bit keystore outside the repository (for example
   with `keytool`), with a long validity and a strong random password.
2. Update all four GitHub Actions secrets (`GLINT_KEYSTORE_BASE64`,
   `GLINT_KEYSTORE_PASSWORD`, `GLINT_KEY_ALIAS`, `GLINT_KEY_PASSWORD`).
3. Commit and push to `main` (bump the base `versionName`/`versionCode` in
   `android/app/build.gradle.kts` if appropriate); `.github/workflows/build.yml`
   stamps a new per-run version, builds and signs the APK, and publishes it.
4. Say in the release notes that the signing key changed, so users must
   uninstall the old app before installing the new build.
5. Delete the old secrets from the repository and the old keystore from
   wherever it was stored. If it was ever committed, rewrite history as well.

### Old builds (up to v0.3.4) and the removed key

`android/keystore/glint-release.p12` and its password were committed to this
repository from v0.2.0. The file and the password string have been removed from
the working tree and from all branches and tags, and the rewritten history has
been force-pushed. The old key is permanently public: anyone who cloned or
downloaded the repository may still have a copy, and removing it from history
does not revoke it. Its certificate SHA-256 was
`D9:E7:0D:DC:91:07:A5:25:E6:67:02:46:E8:93:5A:59:12:92:21:7B:BD:F6:00:7C:92:86:67:EC:CB:B7:E4:0D`.
An APK signed with the old key is still accepted as an update by any phone that
has a build signed with that key.

What this means:

- **Do not install release APKs up to v0.3.4.** Treat them as untrusted:
  anyone can build an APK signed with a key Android accepts as an update for
  `ai.glint.app`. Old release assets stay on GitHub for history but are not
  safe to use.
- **If a build up to v0.3.4 is installed, uninstall it first.** v0.3.5 is
  signed with the new key; Android refuses to install it over an old build
  until the old app is removed. Uninstalling also deletes the app's private
  files, including a downloaded model, so plan for that before you do it.
- **Install v0.3.5 or later, or build from source**, and check the certificate
  fingerprint shown above (the v0.3.5 release APK has been checked: it is signed
  with the new key).
- Old commits and objects may stay in GitHub's caches or stay reachable by
  their old commit URLs for some time even though no branch or tag points to
  them. Do not trust old archives or forks as a source of release builds.

## Notes on the design

- Model weights are not stored in this repository. The Android app downloads
  them from Hugging Face into its private storage; reports about `ModelInstaller`
  accepting mismatched sizes or unrequested paths are in scope.
- The local server (`glint serve`) binds `127.0.0.1` by default and has optional
  bearer-token authentication (`--token <value>` or `GLINT_TOKEN`), off by
  default. When a token is set, every `/v1/*` request needs
  `Authorization: Bearer <value>` and otherwise gets HTTP 401 with an
  OpenAI-shaped JSON error; `/health` stays open. The token is sent in plain HTTP
  (no TLS) and there is no rate limiting. `--host` can expose the server to the
  network; do not do that without a token and a trusted network. The Android app
  does not set a token and starts the engine on `127.0.0.1` only. Reports about the
  server exposing files or shell access beyond its API, or about an authentication
  bypass, are in scope.
- The engine is plain file parsing of untrusted `.glint` files and tokenizer
  data. Crashes, out-of-bounds reads or memory-safety bugs there are in scope.
- Release signing secrets belong only in GitHub Actions secrets. Never paste
  them into issues, logs or pull requests. Reports about leaked or misused
  release credentials are in scope.
