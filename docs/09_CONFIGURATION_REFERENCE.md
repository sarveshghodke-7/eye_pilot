# 9. Configuration & Shortcut Reference

All runtime settings are validated through Pydantic models in [settings.py](file:///d:/EyePilot/eye_pilot/src/eyecontrol/config/settings.py) via `EyeControlSettings` (`load_settings(path)`).

---

## Keyboard & UI Shortcuts
| Action | Shortcut / Control | Notes |
|---|---|---|
| Emergency Pause / Resume | `Ctrl+Alt+P` | Also in Tray menu and Diagnostics button |
| Quick 1-Point Re-Center | `Ctrl+Alt+C` | Disabled when `Allow 1-pt re-center` is unchecked |
| Toggle 3×2 Tile Selector | `Ctrl+Alt+T` | Diagnostics checkbox & Tray menu |
| Cancel Active Tile / Trial | `Esc` or `Double-Blink` | Returns to 3×2 regions or cancels prompt |

---

## Settings Sections & Verified Defaults

### `camera` (`CameraConfig`)
- `index = 0` — OpenCV camera index.
- `width = 1280`, `height = 720`, `fps = 30` — capture target with graceful fallback.
- `stale_frame_timeout_s = 2.0` — stale camera recovery timeout.
- `mirror_horizontal = True` — flips horizontal eye coordinates to match user screen left/right (toggling live invalidates prior calibration).

### `blink` (`BlinkConfig`)
- `close_threshold = 0.55`, `open_threshold = 0.38` — blendshape hysteresis thresholds.
- `min_blink_duration_s = 0.05`, `max_blink_duration_s = 0.65` — ordinary blink duration bounds.
- `long_blink_min_s = 0.40`, `long_blink_max_s = 0.80` — deliberate confirmation blink window.
- `pause_closure_min_s = 1.50` — sustained closure duration to toggle `PREVIEW <-> PAUSED`.
- `confirm_gesture_mode = "long_blink"` — `"long_blink"` (ignores ordinary blinks) or `"single_blink"`.
- `double_blink_window_s = 0.72` — checks 2nd blink onset relative to 1st reopen.
- `cooldown_s = 0.45`, `post_blink_suppress_s = 0.25`, `require_both_eyes = True`.

### `zones` (`GazeZoneConfig`)
- `top_zone_max_y = 0.18`, `bottom_zone_min_y = 0.82`, `left_zone_max_x = 0.18`, `right_zone_min_x = 0.82`, `neutral_margin = 0.05`.
- `scroll_dwell_s = 0.45`, `scroll_cooldown_s = 0.70`.
- `nav_dwell_s = 0.60`, `nav_confirm_window_s = 2.50`, `nav_cooldown_s = 1.20`.
- `movement_delta_threshold = 0.18`, `movement_window_s = 0.40`, `movement_cooldown_s = 0.75`.

### `calibration` (`CalibrationConfig`)
- `margin_norm = 0.04`, `samples_per_target = 22`, `min_samples_per_target = 8`, `settle_discard_s = 0.35`.
- `max_acceptable_mean_error_norm = 0.22`, `ridge_alpha = 1.5`, `max_feature_mad_z = 2.4`.
- `enable_homography = True`, `head_confound_corr_threshold = 0.50`, `refine_with_held_out_targets = True`.
- `max_recenter_offset_norm = 0.24`, `fixed_model_name = "avg_iris_poly2_ridge"`, `allow_recenter = True`.

### `appearance_gaze` (`AppearanceGazeConfig`)
- `enabled = True`, `model_path = "models/mobilenetv2_gaze.onnx"`, `input_size = 448`, `face_crop_margin = 0.22`, `bins = 90`, `bin_width_deg = 4.0`, `angle_offset_deg = 180.0`, `inference_interval_ms = 30`, `run_every_n_frames = 1`.

### `filtering` (`FilterConfig`)
- `enabled = True`, `median_window = 3`, `min_cutoff = 1.15`, `beta = 0.08`, `d_cutoff = 1.0`.
- `dead_zone_norm = 0.010`, `fixation_radius_norm = 0.022`, `saccade_unlock_norm = 0.036`, `fixation_smoothing_alpha = 0.22`.
- `max_jump_norm = 0.45`, `face_loss_hold_s = 0.25`, `blink_hold_s = 1.60`, `post_blink_settle_frames = 2`.

### `targets` (`TargetConfig`) & `tile_selector` (`TileSelectorConfig`)
- `targets`: `enabled = True`, `dwell_s = 0.55`, `grace_period_s = 0.18`, `blink_latch_s = 1.60`, `min_target_confidence = 0.60`, `probe_interval_ms = 120`, `max_area_ratio = 0.55`, `min_control_size_px = 10`, `magnetic_snap_radius_px = 42`, `enable_ocr_fallback = False`.
- `tile_selector`: `enabled = False`, `region_cols = 3`, `region_rows = 2`, `max_tiles_per_page = 6`, `region_hysteresis_norm = 0.03`, `tile_hysteresis_norm = 0.025`, `hover_latch_s = 1.60`, `max_region_scan_nodes = 260`.

### `reading` (`ReadingSessionConfig`) & `gates` (`GateConfig`)
- `reading.default_duration_s = 1800.0` (30 minutes).
- `gates`: `min_accuracy = 0.99`, `confidence_level = 0.95`, `max_reading_false_activations = 0`, `min_reading_duration_s = 1800.0`, `max_median_selection_s = 3.0`.

### `policy` (`ActionPolicyConfig`), `ui` (`UIConfig`), & Top-Level Paths
- `policy`: `initial_mode = PREVIEW`, `allow_execution_phase = False`, `move_os_cursor = False`, `allow_click = False`, `allow_scroll = False`, `allow_app_switch = False`, `allow_close_window = False`.
- `ui`: `alert_duration_ms = 2200`, `high_risk_alert_duration_ms = 3500`, `alert_rate_limit_s = 0.35`, `show_gaze_cursor_overlay = True`, `show_target_highlight_overlay = True`, `gaze_cursor_radius_px = 14`.
- Paths: `calibration_path = "calibration/gaze_calibration.json"`, `calibration_traces_dir = "calibration/traces"`, `event_log_path = "logs/events.jsonl"`, `save_raw_video = False`.
