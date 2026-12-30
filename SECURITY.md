# Security policy

## Reporting a vulnerability

Please report security issues privately through GitHub's
[private vulnerability reporting](https://github.com/Ron-warrior/glint/security/advisories/new)
rather than in a public issue. Include the affected version, steps to reproduce
and what an attacker gains.

## Supported versions

Only the latest release receives fixes.

## The release signing key is in the repository

`android/keystore/glint-release.p12` is committed to this repository, and its
store and key passwords are in `android/app/build.gradle.kts`. The release APKs
are signed with that key.

Anyone who has the repository can therefore build and sign an APK with the same
certificate. Android only checks that an update is signed by the same certificate
as the installed app, so the phone accepts such an APK as a normal update for
`ai.glint.app`, with the same access to the app's data. Treat the release key as
public and compromised: it protects nothing.

The keystore is still in the repository so existing installs can update in place.
It makes the current APK usable for sideloading, not for a public release or a
store listing.

Before a public release, the project needs to:

- create a new signing key and keep it out of the repository, CI logs and build
  artifacts,
- rotate the key: Android cannot update an app across a change of signing key, so
  existing installs must uninstall the old build first or move to a new
  application ID,
- remove the old keystore and its passwords from the repository. Removing it
  does not revoke the old key: an APK signed with the old key is still accepted
  as an update by any install that trusts it.

Until then, check where an APK came from, and build from source if you need to
trust it.

## Notes on the design

- Model weights are not stored in this repository. The Android app downloads
  them from Hugging Face into its private storage; reports about `ModelInstaller`
  accepting mismatched sizes or unrequested paths are in scope.
- The local server (`glint serve`) has no authentication and binds `127.0.0.1`
  by default. `--host` can expose it to the network. Reports about it exposing
  files or shell access beyond its API are in scope.
- The engine is plain file parsing of untrusted `.glint` files and tokenizer
  data. Crashes, out-of-bounds reads or memory-safety bugs there are in scope.
