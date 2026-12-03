# Bazzite Linux Deployment Guide — Decky-NNSR (720p → 1080p AMD XDNA 2 NPU)

All runtime files on **ROG Xbox Ally X** (and other AMD Ryzen AI XDNA 2 + Radeon 890M Bazzite handhelds) live strictly inside **`~/Linux-Auto-SR`** (plus an implicit Vulkan layer manifest under `~/.local/share/vulkan/implicit_layer.d/`) with **ZERO modifications** to Bazzite's immutable `ostree` root filesystem and **ZERO Podman/Distrobox containers at runtime**.

---

## 1. Quick-Start Installation on Bazzite

Switch to Bazzite Desktop Mode (or SSH into your handheld) and run:

```bash
git clone https://github.com/nobrainmonkey/Decky-NNSR.git
cd Decky-NNSR
bash install.sh
```

### What `install.sh` Sets Up Automatically
1. **Self-Contained Vulkan Swapchain Layer (`VK_LAYER_LINUX_autosr`)**:
   - Installs the prebuilt `libc.so.6`-only `libVkLayer_linux_autosr.so` (`prebuilt/linux-x86_64/libVkLayer_linux_autosr.so`) into `~/Linux-Auto-SR/vulkan_layer/` and registers `~/.local/share/vulkan/implicit_layer.d/VkLayer_linux_autosr.json`.
   - Compatible with native Vulkan games, DX9/DX11 (`DXVK`), DX12 (`vkd3d-proton`), **8-bit SDR**, and **UE5 10-bit SDR (`VK_FORMAT_A2B10G10R10_UNORM_PACK32` / `fmt=64`)** across Steam (`pressure-vessel`), GE-Proton, and Flatpak Faugus Launcher.
2. **100% Native Host XDNA 2 NPU Daemon (`autosr-dmabuf-daemon`)**:
   - If AMD's Linux NPU packages (`RAI_1.9_Linux_NPU_XRT.zip` and `ryzen-ai-runtime_1.9.0-1_amd64.deb`) are placed in `~/Downloads`, `install.sh` performs a one-time extraction of `native_sdk/` and immediately stops the temporary build container (`podman ps` remains completely empty at runtime).
   - Managed via `systemd --user` (`linux-autosr-daemon.service`) with `CPUWeight=1000`, `RTKit nice=-15`, Zen 5c E-core affinity (`amd_pstate_highest_perf`), pre-bound `Ort::IoBinding`, and full `2.2 GB` PAM `MEMLOCK` inheritance.
3. **Decky Loader 3.x Quick Access Menu Plugin (`~/homebrew/plugins/linux-autosr/`)**:
   - Uses the pre-built `dist/index.js` bundle (zero Node.js/pnpm needed on the handheld).
   - You can also install the Decky UI directly from `releases/Decky-NNSR-plugin.zip` via **Decky Settings → Developer → Install Plugin from ZIP**.

---

## 2. Usage in Gaming Mode (Steam & Faugus Launcher)

1. Open Steam **Quick Access Menu (`...`) → Linux Auto SR**.
2. Keep **Global Auto-Inject** enabled (no `%command%` launch options needed!).
3. Launch any game and set its in-game resolution to **`1280×720`** (Windowed or Fullscreen):
   - **`Quality` Default Flagship Profile (`s2d_c64b2_m4`, `C=64, B=2`, 96.4K params, `2^-9` residual)**: `#1` deployable quality (`36.50 dB` v2 / `32.98 dB` v3, lowest temporal flicker, crisp artifact-free foliage & HUD), `4.71 ms` idle / **`9.56 ms` F8 heavy load (`57.4%` duty, `10.89 ms` p99, `0.258 ms` jitter)** — rock-solid 60 FPS with generous 25W TDP headroom.
   - **`Perf` Profile (`s2d_c64b1_m4`, `C=64, B=1`, 59.5K params, `2^-9` residual)**: Lowest LPDDR5X DRAM traffic (`64.82 MB` RW), `3.77 ms` idle / **`8.35 ms` F8 60Hz (`50.1%` duty, `12.80 ms` p99)** / **`8.14 ms` F8 120Hz (`464/480` NPU frames)** — ideal for 15W–25W battery play and 120 Hz VRR responsiveness.
4. **Per-Game Profiles**: While a Steam game is running, toggle **"Save Per-Game Config"** in the Decky panel to customize `Enabled`, `Model Profile`, `Async Pacing`, `Neural Detail (res_gain)`, `CAS Sharpness`, and `OSD` independently per `SteamAppId`.
5. **LSFG-VK Compatibility**: If `decky-lsfg-vk` is installed and injects `unset ENABLE_GAMESCOPE_WSI`, click the one-button **LSFG Gamescope WSI Fix** in the panel (full verbatim backup & one-click restore included).

### Optional Manual Launch Wrapper (When Global Auto-Inject Is Off)
```bash
~/Linux-Auto-SR/bin/autosr-launch %command%
```

---

## 3. TDP-Safe NPU Power Policy

Keep the XDNA 2 NPU on its **default automatic DPM power mode (`auto`: `~1–2 W` active, `D3hot ~0 W` idle/bypass)**. Do **not** force `performance` or `turbo` NPU modes — on Ryzen AI Z2 Extreme, CPU + Radeon 890M GPU + XDNA 2 NPU share a single APU PPT envelope (`15–30 W`), and default `auto` DPM already sustains full 60–120 FPS super-resolution without stealing GPU watts.

---

## 4. Clean Uninstall

```bash
bash ~/Linux-Auto-SR/repo/uninstall.sh
```
