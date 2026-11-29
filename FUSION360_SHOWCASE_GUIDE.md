# SynthaCAD v4.5 — Live Fusion 360 Showcase Runbook (5–7 Minutes)

> **Setup Check**: Ensure Fusion 360 is open with **SynthaCAD AI Assistant** docked on the right (Ollama badge green, Fusion 360 (TCP 9876) green). Keep `Modify -> Change Parameters (fx)` ready to open for Act 1.

## Act 1 — Parametric Coupling + Live Motion (90s)
1. Click `[Mechanical] Coupled 6-Bolt Flanged Shaft Coupling` -> click `⚙️ Build + STEP`.
2. **Show Fusion**: 5 native components + `AsBuiltJoints` + `scad_*` parameters synced in `fx`.
3. Drag `Master Shaft Ø` from `30 -> 45 mm`: flanges, bolts, and nuts resize with **0 clashes**.
4. Switch to `Planetary Epicyclic Gearbox` -> click `▶ Play Motion` to animate sun/planet gears live inside Fusion.

## Act 2 — Crash-Shield + Self-Healing Loop (45s)
1. Prompt: `Create a flange with 85mm center bore inside 80mm flange od and 6 bolts` -> click `🔁 Closed-Loop AI`.
2. **Show**: Pre-flight guard blocks impossible geometry -> local Ollama (`qwen2.5:7b`) repairs dimensions -> valid STEP builds cleanly.

## Act 3 — Conversational Morphing + BIM IFC4 + Cutaway (45s)
1. In Macro Studio, click `💬 Morph` with `Make it 2-story with front and back door, gable roof, balcony`.
2. Click `🏠 BIM IFC4` -> point out buildingSMART IDS compliance (`0` schema errors).
3. Click `✂️ Section Cutaway` -> show Fusion live XZ cross-section slice.

## Act 4 — 3D Macro + Arbitrary Prompt + 360° Orbit (45s)
1. Select `macro_car` or `macro_bike` -> click `⚙️ Build Macro + STEP/IFC` -> `🔄 360° Fusion Orbit`.
2. Click `🚀 Rocket` or `💡 Desk Lamp` in Prompt Anything (`🚀 Compose 3D`).
3. Click `🎬 360° Studio GIF` to show rendered turntable preview.

## Act 5 — Gmsh 3D FEA + SIMP Mass Reduction (60s)
1. On any built part, click `🔥 3D Stress FEA` -> show rainbow von Mises stress `CustomGraphicsMesh` + FOS HUD directly inside Fusion 360.
2. Click `🪶 SIMP Lightweight` -> show carved mass-reduction pockets + `~28%` mass saved swapped into Fusion.
3. Click `🧹 Clear Overlays`.

## Act 6 — Domain Depth Challenge (30s)
1. Ask evaluators to pick any branch (`Civil`, `Thermal` + `🌡️ Thermal FEA`, `Biomedical`, `Aeronautical`) or type a custom CAD prompt live.

## Act 7 — CAM + Blueprint Export + 214-Case Proof (45s)
1. Click `📦 CAM + Blueprint ZIP` -> show CNC/FDM G-code toolpath overlay + downloadable engineering package.
2. Click `📊 214-Case Benchmark` -> point out empirical TVR, 0-clash rate, and LoRA SFT JSONL corpus.
