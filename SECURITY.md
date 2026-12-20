# Security policy

## Supported versions

Fixes go into the latest release only ([releases](https://github.com/rbritta/ai-playalong/releases)). Before reporting, check that the problem is still there in it.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately through GitHub instead: on the repository's **Security** tab, choose **Report a vulnerability** ([direct link](https://github.com/rbritta/ai-playalong/security/advisories/new)).

Say which version or commit you used, what an attacker can do, and the smallest example that shows it. Once a fix is released, the advisory is published with credit to you, unless you would rather stay anonymous.

## What counts

ai-playalong reads the audio files and chart you give it, writes stems only to the folder you name, and runs Demucs as a subprocess of the same Python. In scope: a crafted chart or audio file that makes it write outside that folder, run anything else, or hang. Decoding audio is done by librosa, soundfile and ffmpeg; their bugs belong to them.
