from __future__ import annotations

from fastapi.testclient import TestClient

from agent.api import app


def test_studio_and_chat_load_shared_theme_assets() -> None:
    with TestClient(app) as client:
        studio = client.get("/studio")
        chat = client.get("/chat")
        tools = client.get("/demo/tools")
        xrd_phases = client.get(
            "/v1/xrd/phases",
            headers={"X-User-Id": "ui-theme-test"},
        )
        css = client.get("/assets/mat-ai-theme.css")
        rich_js = client.get("/assets/mat-ai-rich-text.js")
        readiness_js = client.get("/assets/mat-ai-research-readiness.js")
        job_stream_js = client.get("/assets/mat-ai-job-stream.js")

    assert studio.status_code == 200
    assert chat.status_code == 200
    assert "/assets/mat-ai-theme.css" in studio.text
    assert "/assets/mat-ai-theme.css" in chat.text
    assert "/assets/mat-ai-rich-text.js" in studio.text
    assert "/assets/mat-ai-rich-text.js" in chat.text
    assert "/assets/mat-ai-research-readiness.js" in studio.text
    assert "/assets/mat-ai-research-readiness.js" in chat.text
    assert "/assets/mat-ai-job-stream.js" in studio.text
    assert "/assets/mat-ai-job-stream.js" in chat.text
    assert 'id="panel-xrd"' in studio.text
    assert 'id="xrdChart"' in studio.text
    assert "/v1/xrd/phases" in studio.text
    assert "white-space: nowrap;" in studio.text
    assert "flex: 0 0 22px;" in studio.text
    assert "font-size: 13px;" in studio.text
    # The welcome conversation keeps its content scroll-free while reserving
    # enough vertical space to anchor the composer in the lower half of the
    # viewport instead of directly below the example cards.
    assert "min-height: min(860px, max(600px, calc(100dvh - 190px)));" in studio.text
    assert "margin-top: clamp(8px, 1.1vh, 14px);" in studio.text
    assert 'id="chatExampleLibrary"' in studio.text
    assert "composer-example-library" in studio.text
    assert 'id="chatPromptCatalog"' in studio.text
    assert "快捷任务" in studio.text
    assert "任务示例库" not in studio.text
    prompt_tabs = (
        "materials",
        "crystal",
        "diffraction",
        "spectra",
        "curves",
        "literature",
        "documents",
        "models",
        "compute",
    )
    assert studio.text.count('data-prompt-tab="') == len(prompt_tabs)
    for tab in prompt_tabs:
        assert f'data-prompt-tab="{tab}"' in studio.text
    for label in (
        "材料查询",
        "晶体结构",
        "XRD 分析",
        "图谱识别",
        "曲线与电化学",
        "文献检索",
        "论文与 PDF",
        "模型预测",
        "实验与计算",
    ):
        assert label in studio.text
    assert studio.text.count("data-chat-prompt=") >= 20
    assert studio.text.count('data-open-studio-tab="experiment"') == 4
    for experiment_task in (
        "peaks",
        "fwhm_main_peak",
        "raman_id_ig_ratio",
        "eis_high_freq_intercept",
    ):
        assert f'data-experiment-task="{experiment_task}"' in studio.text
    assert "overflow-x: auto;" in studio.text
    assert "taskSelect.dispatchEvent(new Event(\"change\"));" in studio.text
    assert "quick-grid" not in studio.text
    assert 'id="chatInput" placeholder="输入材料、图谱、文献或实验问题…" rows="2"' in studio.text
    assert "min-height: 64px;" in studio.text
    assert "max-height: 176px;" in studio.text
    assert "CHAT_INPUT_MIN_HEIGHT = 64" in studio.text
    assert "CHAT_INPUT_MAX_HEIGHT = 176" in studio.text
    assert "function resizeChatInput()" in studio.text
    assert 'addEventListener("input", resizeChatInput)' in studio.text
    assert 'document.addEventListener("click", (event) => {' in studio.text
    assert "const clone = welcomeCatalog.cloneNode(true);" in studio.text
    assert "mount.appendChild(clone);" in studio.text
    assert "if (firstReveal) exampleLibrary.open = false;" in studio.text
    for option in (
        'value="ftir"',
        'value="uvvis"',
        'value="uvvis_transmittance"',
        'value="uvvis_reflectance"',
        "uvvis_reflectance:",
        "uvvis_transmittance:",
    ):
        assert option in studio.text
    assert tools.status_code == 200
    assert "/assets/mat-ai-theme.css" in tools.text
    assert css.status_code == 200
    assert "--ma-font-ui" in css.text
    assert ".inline-source" in css.text
    assert ".rich-tone-data" in css.text
    assert ".rich-heading.rich-level-3" in css.text
    assert ".rich-heading.rich-level-4" in css.text
    assert ".ma-readiness-card" in css.text
    assert ".ma-review-panel" in css.text
    assert ".ma-review-correction" in css.text
    assert ".ma-review-correction-grid" in css.text
    assert ".ma-review-revision" in css.text
    assert ".prompt-card" in css.text
    assert ".example-card" not in css.text
    assert rich_js.status_code == 200
    assert "replaceChildren" in rich_js.text
    assert "rich-level-${heading[1].length}" in rich_js.text
    assert 'return "data"' in rich_js.text
    assert '"图谱结论"' in rich_js.text
    assert "⁻¹" in rich_js.text
    # The renderer must construct text nodes rather than interpolate HTML.
    assert "innerHTML" not in rich_js.text
    assert readiness_js.status_code == 200
    assert "MatAiResearchReadiness" in readiness_js.text
    assert "renderReview" in readiness_js.text
    assert "buildCorrectionEditor" in readiness_js.text
    assert "collectCorrections" in readiness_js.text
    assert "ma-review-revision" in readiness_js.text
    assert "correctionRevision" in readiness_js.text
    assert "textContent" in readiness_js.text
    # Readiness and review content comes from tool output; never interpolate it.
    assert "innerHTML" not in readiness_js.text
    assert job_stream_js.status_code == 200
    assert "MatAIJobStream" in job_stream_js.text
    assert "attachment_required" in job_stream_js.text
    assert "model_unavailable" in job_stream_js.text
    assert "maxTransientFailures" in job_stream_js.text
    assert "SSE 连接中断" in job_stream_js.text
    assert "pollJob" in job_stream_js.text
    for retired in (
        "experimentContextDialog",
        "experimentContextOpen",
        "context-trigger",
        "experiment_context",
        "buildExperimentContextCard",
        "项目上下文",
        "实验上下文",
    ):
        assert retired not in studio.text
    assert "质量分 · 规则自检" in studio.text
    assert "不是“结果正确概率”" in studio.text
    for marker in (
        "working-shell",
        "working-bar",
        "CHAT_STAGE_TITLES",
        "renderChatWorking",
        "formatWaitClock",
        "已等待",
        "Figure ${Number(checkpoint.figures_completed || 0)}",
        "Panel ${Number(checkpoint.panels_completed || 0)}",
        "完整 PDF / 论文图表提取可能需要数分钟",
    ):
        assert marker in studio.text
    assert 'checkpoint: {stage: "submitting"' not in studio.text
    assert 'stage: "submitting"' in studio.text
    assert 'checkpoint: {stage: "pdf_routing"' not in studio.text
    assert "规则质量分" in chat.text
    assert "cm⁻¹" in chat.text
    assert "cm^-1" not in chat.text
    assert "MatAIJobStream?.errorMessage" in chat.text
    assert "MatAIJobStream?.errorMessage" in studio.text
    for marker in (
        "batch-overview",
        "batch-preview-list",
        "batch-preview-item",
        "batch-metric-row",
        "batch-figure-list",
        "buildBatchFigureList",
        "查看完整摘要",
        "Agent 服务器内置",
    ):
        assert marker in studio.text
    for marker in (
        "三步开始材料分析",
        "文献检索只查 Agent 服务器内置的静态快照",
        "本地可留空；远程按部署配置",
    ):
        assert marker in chat.text
    assert "默认只查本地静态文献快照" not in studio.text
    assert "API Key（免登录" not in chat.text
    assert xrd_phases.status_code == 200
    assert xrd_phases.json()["default_source"] == "local"
    assert xrd_phases.json()["materials_project"][
        "network_used_by_default"
    ] is False


def test_studio_consolidates_materials_project_workspace() -> None:
    with TestClient(app) as client:
        studio = client.get("/studio")

    assert studio.status_code == 200
    html = studio.text
    for marker in (
        'data-tab="materials"',
        'id="mpSubnav"',
        'data-mp-tab="discovery"',
        'data-mp-tab="archive"',
        'id="panel-discovery"',
        'id="panel-archive"',
        'id="discoveryResults"',
        'id="archiveResults"',
        "Materials Project（在线 API）",
        "不使用本地 summary.jsonl 审计副本",
    ):
        assert marker in html
    assert 'data-tab="discovery"' not in html
    assert 'data-tab="archive"' not in html
    for retired in (
        'data-tab="defect"',
        'data-mp-tab="defect"',
        'id="panel-defect"',
        'id="defectResults"',
        'submitTool("plan_defect_study"',
        "空位准备",
        "空位候选与研究准备",
        "这不是完整缺陷研究结果",
        "缺陷研究",
    ):
        assert retired not in html
    # The new browser entries are thin UI adapters over existing MCP tools.
    assert 'submitTool("discover_materials"' in html
    assert 'submitTool("compare_materials"' in html
    assert "8110" not in html


def test_static_pages_are_cacheable_and_compressed() -> None:
    with TestClient(app) as client:
        studio = client.get("/studio", headers={"Accept-Encoding": "gzip"})
        css = client.get(
            "/assets/mat-ai-theme.css",
            headers={"Accept-Encoding": "gzip"},
        )

    assert studio.status_code == 200
    assert css.status_code == 200
    assert studio.headers["cache-control"] == "no-cache, max-age=0, must-revalidate"
    assert "public" in css.headers["cache-control"]
    assert studio.headers.get("content-encoding") == "gzip"
    assert css.headers.get("content-encoding") == "gzip"
