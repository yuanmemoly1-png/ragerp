"""Web 界面（Streamlit）。启动：streamlit run app.py"""
import streamlit as st

from src.rag_pipeline import RAGAssistant


@st.cache_resource
def load_assistant():
    return RAGAssistant()


st.set_page_config(page_title="ERP沙盘规则问答助手", page_icon="🎓")
st.title("🎓 企业经营沙盘模拟 · 规则问答助手")
st.caption("基于 RAG（检索增强生成）架构的备赛规则智能问答，参考 Langchain-Chatchat 设计")

assistant = load_assistant()

question = st.text_input("输入你的问题", placeholder="例如：破产的判定条件是什么？")
if st.button("提问", type="primary") and question.strip():
    with st.spinner("检索规则并生成回答中..."):
        try:
            answer, sources = assistant.answer(question)
        except Exception as e:  # 未配置模型 / 网络问题时给出友好提示
            st.error(f"生成回答失败：{e}")
            st.info("提示：请检查 .env 中的 LLM_API_KEY 与 LLM_BASE_URL，或先用 bm25 检索模式。")
            st.stop()
    st.markdown("#### 💬 回答")
    st.write(answer)
    st.markdown("#### 📌 参考来源")
    for s in sources:
        st.markdown(f"- {s}")
else:
    st.markdown("---")
    st.markdown("**试试这些问题：**")
    for demo in ["破产的判定条件是什么？", "长期贷款额度怎么算？", "怎么投广告竞单？", "所有者权益怎么计算？"]:
        if st.button(demo, key=demo):
            with st.spinner("检索规则并生成回答中..."):
                try:
                    answer, sources = assistant.answer(demo)
                except Exception as e:
                    st.error(f"生成回答失败：{e}")
                    st.stop()
            st.markdown("#### 💬 回答")
            st.write(answer)
            st.markdown("#### 📌 参考来源")
            for s in sources:
                st.markdown(f"- {s}")
