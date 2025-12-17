import streamlit as st
import whisper
import os
import tempfile
import numpy as np
from datetime import timedelta

# 设置页面配置
st.set_page_config(
    page_title="粤语 Vlog 自动字幕工具",
    page_icon="🎙️",
    layout="centered"
)

st.title("🎙️ 粤语 Vlog 自动字幕生成器")
st.markdown("上传您的粤语视频或音频文件，自动生成繁体中文字幕。")

# --- 侧边栏设置 ---
with st.sidebar:
    st.header("⚙️ 设置")
    # 云端部署建议使用 base 或 small，large 模型可能会导致内存溢出
    model_size = st.selectbox(
        "选择模型大小 (Model Size)",
        ["base", "small", "medium", "large"],
        index=1,
        help="云端部署建议选择 'base' 或 'small'。'medium' 可能会比较慢，'large' 可能会导致内存不足。"
    )
    st.info("提示：首次运行需要下载模型，请耐心等待。")

# --- 加载 Whisper 模型 (使用缓存避免重复加载) ---
@st.cache_resource
def load_whisper_model(size):
    st.write(f"正在加载 {size} 模型...")
    model = whisper.load_model(size)
    return model

try:
    model = load_whisper_model(model_size)
    st.sidebar.success(f"模型 {model_size} 加载成功！")
except Exception as e:
    st.error(f"模型加载失败: {e}")
    st.stop()

# --- 文件上传 ---
uploaded_file = st.file_uploader("请上传视频或音频文件", type=["mp4", "mov", "avi", "mp3", "wav", "m4a"])

# --- 辅助函数：格式化时间戳 ---
def format_timestamp(seconds):
    td = timedelta(seconds=seconds)
    # timedelta 默认是 days, seconds, microseconds
    # 我们需要格式化为 HH:MM:SS,mmm
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    millis = int(td.microseconds / 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

# --- 主逻辑 ---
if uploaded_file is not None:
    # 显示上传的文件信息
    st.video(uploaded_file) if uploaded_file.type.startswith('video') else st.audio(uploaded_file)
    
    if st.button("🚀 开始转写 (Start Transcription)"):
        with st.spinner("正在处理音频...这可能需要几分钟..."):
            try:
                # 1. 创建临时文件保存上传的内容
                # Streamlit 上传的文件在内存中，Whisper 需要文件路径
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name

                # 2. 调用 Whisper 进行转写
                # language='zh' 强制识别为中文
                # initial_prompt 引导模型输出繁体中文，因为粤语通常用繁体书写
                result = model.transcribe(
                    tmp_file_path, 
                    language="zh", 
                    initial_prompt="以下是使用繁體中文書写的粵語內容。"
                )

                # 3. 处理结果
                st.success("转写完成！")
                
                # 生成 SRT 格式的字幕文本
                srt_content = ""
                plain_text = ""
                
                for i, segment in enumerate(result["segments"]):
                    start = format_timestamp(segment["start"])
                    end = format_timestamp(segment["end"])
                    text = segment["text"].strip()
                    
                    # SRT 格式
                    srt_content += f"{i+1}\n{start} --> {end}\n{text}\n\n"
                    # 纯文本格式
                    plain_text += f"[{start}] {text}\n"

                # 4. 删除临时文件
                os.remove(tmp_file_path)

                # --- 显示与下载结果 ---
                tab1, tab2 = st.tabs(["📄 字幕预览", "📝 纯文本"])
                
                with tab1:
                    st.text_area("SRT 内容", srt_content, height=300)
                    st.download_button(
                        label="📥 下载 SRT 字幕文件",
                        data=srt_content,
                        file_name="subtitle.srt",
                        mime="text/plain"
                    )
                
                with tab2:
                    st.text_area("纯文本内容", plain_text, height=300)
                    st.download_button(
                        label="📥 下载纯文本文件",
                        data=plain_text,
                        file_name="transcription.txt",
                        mime="text/plain"
                    )

            except Exception as e:
                st.error(f"处理过程中发生错误: {e}")
                # 尝试清理临时文件
                if 'tmp_file_path' in locals() and os.path.exists(tmp_file_path):
                    os.remove(tmp_file_path)
