import { useEffect, useState, FC } from "react";
import { callable, definePlugin } from "@decky/api";
import {
  ButtonItem,
  PanelSection,
  PanelSectionRow,
  SliderField,
  ToggleField,
  staticClasses,
} from "@decky/ui";
import { FaMicrochip } from "react-icons/fa";

interface AutoSRTelemetry {
  active: boolean;
  upscaling_enabled: boolean;
  fps: number;
  last_npu_ms: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  p99_jitter_ms: number;
  app_res: string;
  out_res: string;
  mem_mode: string;
  app_id?: string;
  exe_name?: string;
  frame_idx: number;
  npu_frames: number;
  stale: boolean;
}

interface CurrentAppInfo {
  app_id: string;
  app_name: string;
  use_per_game: boolean;
}

interface AutoSRState {
  enabled: boolean;
  global_inject: boolean;
  profile: "quality" | "perf";
  pacing_mode: "auto" | "coherent_1f" | "zero_lag";
  res_gain: number;
  sharpness: number;
  show_overlay: boolean;
  debug_mode: boolean;
  capture_id: number;
  current_app?: CurrentAppInfo;
  per_game_count?: number;
  daemon_running: boolean;
  active_model: string;
  sock_path: string;
  launch_option: string;
  faugus_flatpak_installed: boolean;
  telemetry: AutoSRTelemetry;
  lsfg_conflict?: {
    has_conflict: boolean;
    can_restore?: boolean;
    message: string;
  };
  lsfg_present?: boolean;
  capture_dir: string;
  capture_count: number;
  npu_power_policy: string;
}

interface ActionResult {
  ok: boolean;
  message: string;
  command?: string;
  capture_id?: number;
  capture_dir?: string;
  capture_count?: number;
}

const getState = callable<[app_id?: string, app_name?: string], AutoSRState>("get_state");
const setUsePerGame = callable<[app_id: string, app_name: string, use_per_game: boolean], AutoSRState>("set_use_per_game");
const setEnabled = callable<[enabled: boolean, app_id?: string], AutoSRState>("set_enabled");
const setGlobalInject = callable<[global_inject: boolean], AutoSRState>("set_global_inject");
const setProfile = callable<[profile: "quality" | "perf", app_id?: string], AutoSRState>("set_profile");
const setPacingMode = callable<[pacing_mode: "auto" | "coherent_1f" | "zero_lag", app_id?: string], AutoSRState>("set_pacing_mode");
const setResGain = callable<[res_gain: number, app_id?: string], AutoSRState>("set_res_gain");
const setSharpness = callable<[sharpness: number, app_id?: string], AutoSRState>("set_sharpness");
const setShowOverlay = callable<[show_overlay: boolean, app_id?: string], AutoSRState>("set_show_overlay");
const setDebugMode = callable<[debug_mode: boolean], AutoSRState>("set_debug_mode");
const triggerFrameCapture = callable<[], ActionResult>("trigger_frame_capture");
const configureFaugusFlatpak = callable<[], ActionResult>("configure_faugus_flatpak");
const fixLsfgGamescopeWsi = callable<[], ActionResult>("fix_lsfg_gamescope_wsi");
const restoreLsfgGamescopeWsi = callable<[], ActionResult>("restore_lsfg_gamescope_wsi");
const resetPluginDefaults = callable<[app_id?: string, app_name?: string], AutoSRState>("reset_plugin_defaults");

function readGamingModeRunningApp(): { appId: string; appName: string } {
  try {
    const running = typeof SteamUIStore !== "undefined" ? SteamUIStore?.MainRunningApp : undefined;
    if (running && running.appid) {
      return {
        appId: String(running.appid),
        appName: String(running.display_name || ""),
      };
    }
  } catch {
    // Ignore outside Steam Gaming Mode
  }
  return { appId: "", appName: "" };
}

const Content: FC = () => {
  const [st, setSt] = useState<AutoSRState | null>(null);
  const [faugusMsg, setFaugusMsg] = useState<string>("");
  const [captureMsg, setCaptureMsg] = useState<string>("");
  const [lsfgMsg, setLsfgMsg] = useState<string>("");
  const [resetMsg, setResetMsg] = useState<string>("");

  useEffect(() => {
    let alive = true;
    const poll = () => {
      const { appId, appName } = readGamingModeRunningApp();
      getState(appId, appName)
        .then((next) => {
          if (alive) setSt(next);
        })
        .catch(console.error);
    };
    poll();
    const timer = window.setInterval(poll, 1000);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);

  if (!st) {
    return (
      <PanelSection title="Linux Auto SR (720p → 1080p)">
        <PanelSectionRow>正在读取 XDNA 2 NPU 状态...</PanelSectionRow>
      </PanelSection>
    );
  }

  const curApp = st.current_app;
  const activeAppId = curApp && curApp.use_per_game ? curApp.app_id : "";
  const isQualityActive = st.profile !== "perf";
  const scopeTag = activeAppId
    ? `当前作用范围：本游戏专属 (${curApp?.app_name || activeAppId})`
    : "当前作用范围：全局默认配置";

  const tel = st.telemetry;
  const statusPill = tel && tel.active && !tel.stale
    ? tel.upscaling_enabled
      ? {
          badge: "🟢 超分运行中 (ACTIVE)",
          color: "#2ee59d",
          detail: `${tel.app_res} → ${tel.out_res} • ${(tel.fps ?? 0).toFixed(1)} FPS • NPU ${(tel.last_npu_ms ?? 0).toFixed(1)} ms (${tel.mem_mode ?? "DMA-BUF"})`,
        }
      : {
          badge: "🟡 零功耗旁路 (0% NPU)",
          color: "#f5c542",
          detail: `${tel.app_res} → ${tel.out_res} • ${(tel.fps ?? 0).toFixed(1)} FPS • 真零 NPU 直通`,
        }
    : {
        badge: st.daemon_running
          ? (st.global_inject ? "⚪ 待机就绪 (免启动项已开启)" : "⚪ 待机就绪 (仅手动启动项)")
          : "⚪ 已关闭 (0% NPU)",
        color: "#a0a8b8",
        detail: st.daemon_running
          ? "游戏内分辨率设为 1280×720（窗口或独占全屏，支持 8-bit & UE5 10-bit SDR）自动接管"
          : "NPU 守护进程未运行（0% NPU 负载）",
      };

  const refreshState = () => {
    const { appId, appName } = readGamingModeRunningApp();
    return getState(appId, appName).then(setSt);
  };

  return (
    <>
      {(st.lsfg_conflict?.has_conflict || lsfgMsg) && (
        <PanelSection title="⚠️ LSFG-VK Gamescope WSI 兼容性">
          <PanelSectionRow>
            <div
              style={{
                width: "100%",
                padding: "8px 10px",
                borderRadius: "6px",
                background: st.lsfg_conflict?.has_conflict
                  ? "rgba(255, 159, 67, 0.14)"
                  : "rgba(46, 229, 157, 0.12)",
                borderLeft: `4px solid ${st.lsfg_conflict?.has_conflict ? "#ff9f43" : "#2ee59d"}`,
                fontSize: "11px",
                lineHeight: 1.45,
                color: st.lsfg_conflict?.has_conflict ? "#ffd6a5" : "#c7f9e5",
              }}
            >
              {lsfgMsg || st.lsfg_conflict?.message}
            </div>
          </PanelSectionRow>
          {st.lsfg_conflict?.has_conflict && (
            <PanelSectionRow>
              <ButtonItem
                layout="below"
                description="同步修改 workarounds.json 与 ~/.lsfg（重启不再反弹，随时可恢复）"
                onClick={() => {
                  fixLsfgGamescopeWsi()
                    .then((res) => {
                      setLsfgMsg(res.message);
                      return refreshState();
                    })
                    .catch(console.error);
                }}
              >
                一键解除 LSFG 的 Gamescope WSI 限制
              </ButtonItem>
            </PanelSectionRow>
          )}
        </PanelSection>
      )}

      <PanelSection title="实时状态 (Live Status)">
        <PanelSectionRow>
          <div
            style={{
              width: "100%",
              padding: "8px 10px",
              borderRadius: "6px",
              background: "rgba(255,255,255,0.06)",
              borderLeft: `4px solid ${statusPill.color}`,
            }}
          >
            <div style={{ fontWeight: 700, fontSize: "13px", color: statusPill.color }}>
              {statusPill.badge}
            </div>
            <div style={{ fontSize: "11px", opacity: 0.85, marginTop: "2px" }}>
              {statusPill.detail}
            </div>
          </div>
        </PanelSectionRow>
      </PanelSection>

      {curApp && curApp.app_id && (
        <PanelSection title="按游戏独立配置 (Gaming Mode Per-Game)">
          <PanelSectionRow>
            <ToggleField
              label={`使用按游戏独立配置`}
              description={`${curApp.app_name || `AppID ${curApp.app_id}`} • ${curApp.use_per_game ? "已启用本游戏专属参数" : "当前跟随全局默认"}`}
              checked={curApp.use_per_game}
              onChange={(val: boolean) => {
                setUsePerGame(curApp.app_id, curApp.app_name, val)
                  .then(setSt)
                  .catch(console.error);
              }}
            />
          </PanelSectionRow>
        </PanelSection>
      )}

      <PanelSection title="XDNA 2 NPU 超分 (720p → 1080p)">
        <PanelSectionRow>
          <div style={{ fontSize: "11px", opacity: 0.78, color: activeAppId ? "#74c0fc" : "#b8c0cc" }}>
            {scopeTag}
          </div>
        </PanelSectionRow>

        <PanelSectionRow>
          <ToggleField
            label="开启 Auto SR 超分 (XDNA 2 NPU)"
            description={
              st.enabled
                ? `当前模型: ${st.active_model}`
                : "已切入真零 NPU 旁路（0% NPU 占用，随时秒开恢复）"
            }
            checked={st.enabled}
            onChange={(val: boolean) => {
              setEnabled(val, activeAppId).then(setSt).catch(console.error);
            }}
          />
        </PanelSectionRow>

        <PanelSectionRow>
          <ToggleField
            label="免启动项全局生效 (Steam & Faugus)"
            description="无需填任何 %command%！所有 720p 游戏自动超分，自动排除 Steam 界面与后台进程"
            checked={st.global_inject}
            onChange={(val: boolean) => {
              setGlobalInject(val).then(setSt).catch(console.error);
            }}
          />
        </PanelSectionRow>

        <PanelSectionRow>
          <ToggleField
            label="左上角性能悬浮窗 (OSD)"
            description="在画面左上角显示 ACTIVE/BYPASS 状态、帧率与 NPU 耗时"
            checked={st.show_overlay}
            onChange={(val: boolean) => {
              setShowOverlay(val, activeAppId).then(setSt).catch(console.error);
            }}
          />
        </PanelSectionRow>

        <PanelSectionRow>
          <SliderField
            label="AI 细节重建强度 (Neural Detail)"
            description="XDNA 2 神经残差强度（0.0 = 纯 Catmull-Rom，1.0 = 标准默认）"
            value={st.res_gain}
            min={0.0}
            max={1.5}
            step={0.05}
            showValue={true}
            onChange={(val: number) => {
              setSt({ ...st, res_gain: val });
              setResGain(val, activeAppId).then(setSt).catch(console.error);
            }}
          />
        </PanelSectionRow>

        <PanelSectionRow>
          <SliderField
            label="抗振铃锐化 (CAS Sharpness)"
            description="默认 0.00（纯净 AI / 省 GPU）；TAA 偏糊 3A 游戏建议调至 0.15"
            value={st.sharpness}
            min={0.0}
            max={1.0}
            step={0.05}
            showValue={true}
            onChange={(val: number) => {
              setSt({ ...st, sharpness: val });
              setSharpness(val, activeAppId).then(setSt).catch(console.error);
            }}
          />
        </PanelSectionRow>
      </PanelSection>

      <PanelSection title="NPU 模型方案 (M4 2^-9 精准剪枝 • 支持局内热切换)">
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description="s2d_c64b2_m4 (96K C64B2 • 2^-9 残差) • 9.56ms F8 / 57.4% 负载 / 36.50 dB 画质最优 (稳 60FPS)"
            onClick={() => setProfile("quality", activeAppId).then(setSt).catch(console.error)}
          >
            {isQualityActive ? "● Quality: s2d_c64b2_m4 — 当前启用" : "Quality: s2d_c64b2_m4 (默认旗舰 60FPS)"}
          </ButtonItem>
        </PanelSectionRow>
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description="s2d_c64b1_m4 (59K C64B1 • 64.8MB 最低带宽) • 8.35ms F8 / 50.1% 负载 / 120Hz 高刷 & 25W 省电"
            onClick={() => setProfile("perf", activeAppId).then(setSt).catch(console.error)}
          >
            {st.profile === "perf" ? "● Perf: s2d_c64b1_m4 — 当前启用" : "Perf: s2d_c64b1_m4 (8.35ms F8 / 120Hz)"}
          </ButtonItem>
        </PanelSectionRow>
        <PanelSectionRow>
          <div style={{ fontSize: "11px", opacity: 0.75 }}>
            功耗策略: {st.npu_power_policy}
          </div>
        </PanelSectionRow>
      </PanelSection>

      <PanelSection title="异步帧对齐模式 (Async Pacing)">
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description="新槽位到达时走 1 帧严格对齐；复用槽位当帧立即切 u_cur_lr 运动掩码残差对齐，消除 [1,1,2] 卡顿（默认推荐）"
            onClick={() => setPacingMode("auto", activeAppId).then(setSt).catch(console.error)}
          >
            {st.pacing_mode === "auto" ? "● Auto 智能双模 (推荐)" : "Auto 智能双模"}
          </ButtonItem>
        </PanelSectionRow>
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description="新槽位严格 1 帧同源对齐，复用槽位当帧即时切换最新 u_cur_lr + 运动掩码对齐（画质优先且无卡顿）"
            onClick={() => setPacingMode("coherent_1f", activeAppId).then(setSt).catch(console.error)}
          >
            {st.pacing_mode === "coherent_1f" ? "● 1帧严格对齐 (画质优先)" : "1帧严格对齐 (画质优先)"}
          </ButtonItem>
        </PanelSectionRow>
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description="零额外帧延迟 + 模糊亮度运动掩码（竞技 FPS 专用）"
            onClick={() => setPacingMode("zero_lag", activeAppId).then(setSt).catch(console.error)}
          >
            {st.pacing_mode === "zero_lag" ? "● 零延迟运动掩码 (竞技)" : "零延迟运动掩码 (竞技)"}
          </ButtonItem>
        </PanelSectionRow>
      </PanelSection>

      <PanelSection title="调试与抓图 (Debug Mode)">
        <PanelSectionRow>
          <ToggleField
            label="开启调试抓图与帧时间遥测"
            description="支持局内一键抓拍 720p 原图 + 1080p 超分图对比并查看 P99 抖动"
            checked={st.debug_mode}
            onChange={(val: boolean) => {
              setDebugMode(val).then(setSt).catch(console.error);
            }}
          />
        </PanelSectionRow>

        {st.debug_mode && (
          <>
            <PanelSectionRow>
              <ButtonItem
                layout="below"
                description={
                  captureMsg ||
                  `已保存帧对: ${st.capture_count} • 目录: ${st.capture_dir}`
                }
                onClick={() => {
                  triggerFrameCapture()
                    .then((res) => {
                      setCaptureMsg(res.message);
                      return refreshState();
                    })
                    .catch(console.error);
                }}
              >
                抓拍当前 720p + 1080p 对比帧对
              </ButtonItem>
            </PanelSectionRow>
            <PanelSectionRow>
              <div style={{ fontSize: "11px", opacity: 0.8, fontFamily: "monospace", wordBreak: "break-all" }}>
                frame={tel.frame_idx ?? 0} npu={(tel.last_npu_ms ?? 0).toFixed(1)}ms P99={(tel.p99_ms ?? 0).toFixed(1)}ms (jitter {(tel.p99_jitter_ms ?? 0).toFixed(1)}ms) {tel.mem_mode ?? "STANDBY"}
              </div>
            </PanelSectionRow>
          </>
        )}
      </PanelSection>

      <PanelSection title="恢复与重置 (Restore & Reset)">
        {(st.lsfg_present || st.lsfg_conflict?.can_restore) && (
          <PanelSectionRow>
            <ButtonItem
              layout="below"
              description={lsfgMsg || "切回 Decky LSFG-VK 原始设置（还原 workarounds.json 与 ENABLE_GAMESCOPE_WSI=0）"}
              onClick={() => {
                restoreLsfgGamescopeWsi()
                  .then((res) => {
                    setLsfgMsg(res.message);
                    return refreshState();
                  })
                  .catch(console.error);
              }}
            >
              恢复 Decky LSFG-VK 原始设置
            </ButtonItem>
          </PanelSectionRow>
        )}
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description={resetMsg || `重置全局参数并清空所有按游戏独立配置（当前已保存 ${st.per_game_count ?? 0} 个游戏）`}
            onClick={() => {
              const { appId, appName } = readGamingModeRunningApp();
              resetPluginDefaults(appId, appName)
                .then((next) => {
                  setSt(next);
                  setResetMsg("已恢复 Linux Auto SR 默认设置！");
                })
                .catch(console.error);
            }}
          >
            恢复 Auto SR 默认设置
          </ButtonItem>
        </PanelSectionRow>
      </PanelSection>

      <PanelSection title="Faugus Flatpak 桥接">
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            description={faugusMsg || "刷新 Flatpak 版 Faugus Launcher 权限（插件启动时已自动配置）"}
            onClick={() => {
              configureFaugusFlatpak()
                .then((res) => setFaugusMsg(res.ok ? `OK: ${res.message}` : res.message))
                .catch(console.error);
            }}
          >
            刷新 Faugus Flatpak 零拷贝桥接
          </ButtonItem>
        </PanelSectionRow>
        <PanelSectionRow>
          <div style={{ fontSize: "11px", opacity: 0.65, wordBreak: "break-all" }}>
            全局免启动项已启用；若关闭全局模式，可选手动启动项：<code>{st.launch_option}</code>
          </div>
        </PanelSectionRow>
      </PanelSection>
    </>
  );
};

export default definePlugin(() => {
  return {
    name: "Linux Auto SR",
    titleView: <div className={staticClasses.Title}>Linux Auto SR (XDNA 2)</div>,
    content: <Content />,
    icon: <FaMicrochip />,
    onDismount() {},
  };
});
