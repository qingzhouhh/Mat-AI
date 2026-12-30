# Mat-AI Studio UI Adjustment Report

- Date: 2026-12-30 UTC
- Repository: `/root/autodl-tmp/mat-ai/projects/material-agent`
- Service: `http://127.0.0.1:8090/studio`
- Scope: small, local CSS/HTML adjustments only; no service, dependency, model, production configuration, or Holdout changes were made.

## 1. Free-chat initial view

The initial welcome state now sizes to its content instead of forcing the full conversation shell height. This removes the internal scroll area that previously clipped or hid part of the welcome content.

Changes in `web/studio.html`:

- `.chat-shell` is capped at `min(1120px, 100%)`, uses `100dvh`, and keeps a maximum height of `860px` for active conversations.
- `.chat-shell.is-welcome` uses `height: auto`, `min-height: 0`, `max-height: none`, and `overflow: visible`.
- `.chat-shell.is-welcome .messages` disables inner scrolling while the welcome page is visible.
- The welcome content is narrower (`760px`), with reduced logo, heading, paragraph, onboarding-step, example-tip, and example-card spacing.
- `appendChat()` removes `is-welcome` when the first message is rendered, restoring normal message scrolling for long conversations.
- The composer padding and textarea minimum height were reduced slightly.

Relevant locations:

- `web/studio.html:829` - chat shell and welcome-state sizing
- `web/studio.html:858` - welcome layout density
- `web/studio.html:4589` - transition from welcome state to active conversation
- `web/assets/mat-ai-theme.css:205` - compact scope-note styling

## 2. Visualization and delivery spacing

The visualization cards and delivery dialog now consume less whitespace while preserving rendering and download controls.

Changes:

- `.analysis-visual` uses `auto-fit` cards with a `132px` minimum and a `6px` gap.
- Metric-card padding, label size, value size, and chart/download spacing were reduced.
- `.artifact-download-grid` uses tighter spacing; download tiles use a `44px` thumbnail column and `44 x 38px` previews.
- `dialog.delivery-dialog` is wider (`min(1040px, 100vw - 28px)`) and allows up to `min(90vh, 920px)`.
- Dialog header/body padding and answer/download-heading margins were reduced.
- Research Workbench panel gap, intro padding, detail-pane minimum height, and inner padding were compacted (`web/assets/mat-ai-workbench.css`).

## 3. Verification performed

- `GET /studio` returned HTTP 200 with 218,544 bytes.
- `GET /assets/mat-ai-workbench.css` returned HTTP 200 with 8,803 bytes.
- The served HTML contains the new welcome-state class, CSS rule, compact dialogue sizing, metric auto-fit rule, and reduced answer margin.
- The existing UI/regression suite passed as part of `pytest -q agent/tests`: 1513 passed.
- Python compilation, `git diff --check`, release security check, and the 7-server/44-tool MCP check all passed.

## 4. Rendering limitation

This environment does not contain Chromium, Playwright, Selenium, or Pyppeteer. Therefore this report verifies the served HTML/CSS and static/behavioral tests, but it does not claim a screenshot-based or real-browser pixel-layout acceptance. A final human visual check in the user's browser is still appropriate, especially on narrow mobile widths.
