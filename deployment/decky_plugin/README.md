# Decky-NNSR (Linux Auto SR) — Decky Loader 3.x Plugin

Real-time game-agnostic **`720p → 1080p` AMD XDNA 2 NPU Neural Super-Resolution** Quick Access Menu (`...`) plugin for **ROG Xbox Ally X** and AMD Ryzen AI handhelds running Bazzite Linux.

## Key Features
- **100% Native Bazzite Host Execution (Zero Runtime Containers)**: Launches `~/Linux-Auto-SR/bin/autosr-dmabuf-daemon` via `systemd --user` (`linux-autosr-daemon.service`, `CPUWeight=1000`, `RTKit nice=-15`, Zen 5c E-core affinity, full PAM `MEMLOCK` quota).
- **Zero-Launch-Option Global Injection**: Automatically upscales `1280×720` games (Windowed & Fullscreen, **8-bit SDR** & **UE5 10-bit SDR `fmt=64/58`**) to `1920×1080` while excluding non-game processes (`steamwebhelper`, launchers, overlays).
- **Hardware-Co-Designed M4 XDNA 2 Profiles (Mid-Game Hot-Swap, `2^-9` Residual)**:
  - **Quality Default Flagship (`s2d_c64b2_m4`, 96.4K `C=64, B=2`)**: `4.71 ms` idle / `9.56 ms` F8 heavy concurrent load (`57.4%` duty, `10.89 ms` p99), `36.50 dB` v2 / `32.98 dB` v3 (`+2.09 dB` / `+1.86 dB` over `AMD FSR 1.0`).
  - **Perf 120Hz / 25W Battery Profile (`s2d_c64b1_m4`, 59.5K `C=64, B=1`)**: Lowest DRAM bandwidth (`64.82 MB` RW), `3.77 ms` idle / `8.35 ms` F8 60Hz / `8.14 ms` F8 120Hz (`464/480` NPU frames).
- **True Zero-NPU Bypass (`0% NPU`)**: Toggling Super-Resolution off bypasses NPU dispatch completely (`D3hot ~0W`).
- **Gaming Mode Per-Game Profiles**: Automatic `SteamAppId` detection with per-game overrides stored in `~/Linux-Auto-SR/run/per_game/`.
- **Reversible LSFG-VK Gamescope WSI Compatibility & Flatpak Faugus Bridge**: One-click conflict resolution with verbatim backup & one-click restore.

## Installation
- **Full Stack (Recommended)**: Run `bash install.sh` from the repository root (`https://github.com/nobrainmonkey/Decky-NNSR`).
- **Plugin Only**: Run `bash deployment/decky_plugin/install_local_decky.sh` or install `releases/Decky-NNSR-plugin.zip` in Decky Loader (`Developer -> Install Plugin from ZIP`).
