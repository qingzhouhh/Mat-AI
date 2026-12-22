"""Streamlit 交互界面 —— 材料 Agent demo。

启动：streamlit run ui/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import MaterialsAgent, OllamaClient  # noqa: E402
from agent.tool_registry import register_all  # noqa: E402
from mcp_servers.materials_calc import detect_image_type  # noqa: E402

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

st.set_page_config(page_title="材料 Agent demo", page_icon="🧪", layout="wide")
st.title("材料科学 Agent · 本地 demo")
st.caption(f"本地模型 {CFG['ollama']['model']} · MCP 工具封装 · 文献溯源 · 数据不出本机")


@st.cache_resource
def get_agent() -> MaterialsAgent:
    client = OllamaClient(
        base_url=CFG["ollama"]["base_url"],
        model=CFG["ollama"]["model"],
        timeout=CFG["ollama"]["timeout"],
        backend=CFG["ollama"].get("backend", "ollama"),
    )
    agent = MaterialsAgent(client)
    register_all(agent)
    return agent


agent = get_agent()
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("系统状态")
    ok = agent.client.is_ready()
    st.write(f"Ollama：{'已就绪' if ok else '未启动'}")
    st.write(f"已装模型：{', '.join(agent.client.list_models()) or '无'}")
    st.divider()
    st.markdown(
        "**对标 MatMind 三大组件**\n\n"
        "1. 多专家机制 → 三类 MCP 工具\n"
        "2. CoT+RAG → 轨迹+文献溯源\n"
        "3. 多智能体 → 规划/执行/验证"
    )

st.subheader("📷 图片输入（自动路由到材料工具）")
st.caption("上传显微图 → 晶粒/颗粒统计；上传 XRD 谱图 → 峰位提取。图片作为工具输入，不依赖模型'看懂'图片。")
uploaded = st.file_uploader(
    "上传材料图片（PNG/JPG/TIF）",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
)
image_path = None
if uploaded is not None:
    upload_dir = ROOT / "data" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    image_path = upload_dir / uploaded.name
    image_path.write_bytes(uploaded.getbuffer())
    st.image(str(image_path), caption=f"已上传：{uploaded.name}", use_column_width=True)
    # 预览识别结果（与 Agent 路由共用同一工具）
    det = detect_image_type(image_path=str(image_path))
    st.info(f"图片类型识别：**{det['result'].get('type')}** — {det['result'].get('hint', '')}")

question = st.text_input(
    "输入材料科学问题：",
    placeholder="例如：SiO2 的元素组成是多少？/ 分析这张图的晶粒",
)

ask = st.button("提问")
if ask and (question or image_path):
    # 有图片时把路径注入问题，触发 Agent 的确定性图片路由
    if image_path:
        prompt = (question or "分析这张图片") + f" 图片路径：{image_path}"
    else:
        prompt = question
    with st.spinner("本地推理中…"):
        result = agent.run(prompt)
    result["question"] = question or f"[图片分析] {getattr(image_path, 'name', '')}"
    st.session_state.history.append(result)

for item in reversed(st.session_state.history):
    st.markdown(f"**问：** {item['question']}")
    st.markdown(f"**答：** {item['answer']}")
    with st.expander("推理轨迹与证据"):
        st.code(f"trace_id={item.get('trace_id')}")
        st.json({"trace": item["trace"], "verification": item["verification"]})
        if item["evidence"]:
            for ev in item["evidence"]:
                st.markdown(f"工具：`{ev['tool']}` 参数：`{ev['args']}`")
                st.json(ev["result"])
    st.divider()
