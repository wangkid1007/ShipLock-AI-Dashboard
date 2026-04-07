import streamlit as st
import pandas as pd
import numpy as np
import time
import plotly.express as px
import plotly.graph_objects as go

# ================= 1. 全局页面配置 =================
st.set_page_config(
    page_title="AI 智控船闸调度系统 | 提效降碳",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义一些简单的 CSS 让指标卡更好看
st.markdown("""
<style>
    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
        color: #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

# ================= 2. 页面标题与头部 =================
st.title("🚢 高水头船闸“提效降碳”智慧调度云平台")
st.markdown("基于 **DBO-SAO-RBF 耦合神经网络** 与 **“明沟+盖板”物理消能** 的软硬协同智能中枢。")
st.markdown("---")

# ================= 3. 侧边栏：数字孪生控制台 =================
with st.sidebar:
    st.header("⚙️ 实时工况特征录入")

    st.subheader("I. 船舶参数")
    tonnage = st.number_input("进闸船舶总吨位 (t)", min_value=1000, max_value=10000, value=3000, step=500)

    st.subheader("II. 水文参数")
    design_head = st.slider("设计水头 (m)", 10.0, 50.0, 35.0, 0.5)
    initial_head = st.slider("初始水深 (m)", 1.0, 20.0, 5.0, 0.5)

    st.subheader("III. 模型参数 (AI大脑)")
    dbo_iterations = st.slider("DBO 全局寻优迭代次数", 50, 500, 200, 50)

    st.markdown("---")
    run_btn = st.button("🚀 启动 AI 极限系缆力寻优", type="primary", use_container_width=True)

# ================= 4. 主体布局：使用标签页分类信息 =================
tab1, tab2, tab3 = st.tabs(["🎯 实时调度大厅", "📊 复合消能流场分析", "🌱 全生命周期双碳效益"])

# 模拟基础数据计算 [cite: 63, 64, 94]
optimal_time = max(4.0, 10.0 - (tonnage / 2500) + (design_head / 30))
traditional_time = 10.0
time_saved = traditional_time - optimal_time
fuel_saved = (time_saved / 60) * 45  # 假设怠速油耗 45kg/h
carbon_reduced = fuel_saved * 3.17  # 柴油碳排因子

if run_btn:
    # 进度条模拟真实运算
    progress_text = "系统正在接入 RBF 高维映射网络..."
    my_bar = st.progress(0, text=progress_text)
    for percent_complete in range(100):
        time.sleep(0.01)
        my_bar.progress(percent_complete + 1, text=f"调用 SHAP 归因分析逆向推演中... {percent_complete + 1}%")
    time.sleep(0.5)
    my_bar.empty()  # 计算完成后清空进度条

    st.toast('✅ 最优解推演完成！', icon='🎉')

with tab1:
    st.subheader("1. AI 决策输出指标")
    if run_btn:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("最优阀门开启时间", f"{optimal_time:.1f} 分钟", f"-{time_saved:.1f} 分钟 (较经验值)",
                    delta_color="inverse")
        col2.metric("模型置信度 (R²)", "0.921", "极佳", delta_color="normal")
        col3.metric("相对误差 ±20% 占比", "85.0%", "高精度", delta_color="normal")
        col4.metric("预测极值系缆力", "7,850 kN", "距红线 150 kN", delta_color="inverse")

        st.markdown("---")
        st.subheader("2. 实时系缆力动态对比监控 (预测值)")

        # 使用 Plotly 绘制高级交互式曲线图
        time_series = np.linspace(0, 10, 100)
        # 模拟：传统调度波动大且时间长，AI 调度时间短且波动小被截断
        trad_force = np.sin(time_series * 1.5) * 20 + 60 + np.random.randn(100) * 2
        ai_force = np.sin(time_series[:int(len(time_series) * 0.7)] * 1.5) * 12 + 45 + np.random.randn(70) * 1.5

        fig_force = go.Figure()
        fig_force.add_trace(go.Scatter(x=time_series, y=trad_force, mode='lines', name='传统经验调度 (10分钟)',
                                       line=dict(color='gray', dash='dash')))
        fig_force.add_trace(
            go.Scatter(x=time_series[:70], y=ai_force, mode='lines', name=f'AI 预测调度 ({optimal_time:.1f}分钟)',
                       line=dict(color='#1f77b4', width=3)))

        # 添加安全红线
        fig_force.add_hline(y=85, line_dash="dot", annotation_text="安全规范极限系缆力",
                            annotation_position="top right", line_color="red")

        fig_force.update_layout(xaxis_title="开启时间 (分钟)", yaxis_title="纵向系缆力 (kN)", template="plotly_white",
                                height=400)
        st.plotly_chart(fig_force, use_container_width=True)

    else:
        st.info("💡 平台就绪。请在左侧面板录入工况特征，启动智控引擎。")

with tab2:
    st.subheader("复合分层消能结构综合效能评估")
    st.markdown("通过硬件结构（明沟+盖板/格栅）改善水动力学本源，大幅提升流场综合均匀度 ($C_s$) [cite: 46]。")

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        # 雷达图对比
        categories = ['流速削减率', '涡旋破碎能力', '紊动能控制', '停泊平稳度', '空间利用率']
        fig_radar = go.Figure()
        fig_radar.add_trace(
            go.Scatterpolar(r=[30, 40, 20, 50, 40], theta=categories, fill='toself', name='传统明沟消能'))
        fig_radar.add_trace(
            go.Scatterpolar(r=[85, 90, 95, 88, 92], theta=categories, fill='toself', name='复合分层消能 (本系统)'))
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=True)
        st.plotly_chart(fig_radar, use_container_width=True)

    with col_t2:
        st.markdown("#### 核心流体力学参数对比")
        df_fluid = pd.DataFrame({
            "评估指标": ["主射流核心流速", "紊动能极值 ($m^2/s^2$)", "结构影响系数 $\\alpha$"],
            "传统方案": ["3.16 m/s", "0.11", "1.61"],
            "本系统方案": ["2.43 m/s", "0.03", "0.65"]
        })
        st.table(df_fluid)

with tab3:
    st.subheader("双轮驱动碳减排效益核算 (演示单次数据)")
    if run_btn:
        c1, c2 = st.columns(2)
        with c1:
            st.success(
                f"**运行期 (软赋能)**: 单次过闸预计节约燃油 **{fuel_saved:.2f} kg**，减排 CO₂ **{carbon_reduced:.2f} kg**。")
        with c2:
            st.info(f"**建设期 (硬支撑)**: 相比传统方案，同等安全阈值下可缩减消能室土建体积达 **59.6%** [cite: 94]。")

        # 瀑布图展示减碳效果
        fig_waterfall = go.Figure(go.Waterfall(
            name="20", orientation="v",
            measure=["relative", "relative", "total"],
            x=["传统基准碳排 (运行+建设估算)", "本系统综合减排量", "最终净碳排"],
            textposition="outside",
            y=[500, -280, 220],
            connector={"line": {"color": "rgb(63, 63, 63)"}},
        ))
        fig_waterfall.update_layout(title="单次枢纽运行周期综合碳排放对比", showlegend=False, template="plotly_white")
        st.plotly_chart(fig_waterfall, use_container_width=True)
    else:
        st.warning("请先运行预测模型获取精确测算数据。")