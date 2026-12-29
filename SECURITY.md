# Security policy

## Reporting a vulnerability

Please report security issues privately through GitHub's
[private vulnerability reporting](https://github.com/Ron-warrior/glint/security/advisories/new)
rather than in a public issue. Include the affected version, steps to reproduce
and what an attacker gains.

## Supported versions

Only the latest release receives fixes.

## Notes on the design

- Model weights are not stored in this repository. The Android app downloads
  them from Hugging Face into its private storage; reports about `ModelInstaller`
  accepting mismatched sizes or unrequested paths are in scope.
- `android/keystore/glint-release.p12` and its passwords in
  `android/app/build.gradle.kts` are committed on purpose: a sideloaded app can
  only install an update signed with the same certificate, and CI must produce
  the same signature as local builds. Its presence alone is therefore not a
  vulnerability. Report it if you can show an attack path through the official
  release channel.
- The local server (`glint serve`) binds for local use. Reports about it
  exposing files or shell access beyond its API are in scope.
- The engine is plain file parsing of untrusted `.glint` files and tokenizer
  data. Crashes, out-of-bounds reads or memory-safety bugs there are in scope.
