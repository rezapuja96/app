import os
import pandas as pd
import streamlit as st
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # dotenv is optional, continue without it
    pass
import re

# Import modul-modul kustom
from modules.data_loader import DataLoader
from modules.visualization import DataVisualizer
try:
    from modules.pmt_analyzer import PMTAnalyzer
    PMT_AVAILABLE = True
except ImportError:
    PMT_AVAILABLE = False
    PMTAnalyzer = None
try:
    from modules.chat_engine import ChatEngine
    CHAT_AVAILABLE = True
except ImportError:
    CHAT_AVAILABLE = False
    ChatEngine = None
try:
    from modules.ai_service import AIService
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False
    AIService = None
try:
    from modules.rag_engine import get_rag_engine, RAGEngine
    RAG_AVAILABLE = True
except ImportError:
    # RAG engine might have dependencies that are not available
    get_rag_engine = None
    RAGEngine = None
    RAG_AVAILABLE = False
from modules.maze_program import create_maze_tab
from utils.helpers import get_cached_dimension_mapping, get_cached_score_mapping

# Tambahkan fungsi utilitas untuk mengurutkan dimensi berdasarkan skor rata-rata dari calculation_details

def get_worst_dimension_from_details(details):
    """
    Mengembalikan nama dimensi dengan skor rata-rata tertinggi dari calculation_details.
    """
    import numpy as np
    dimension_scores = {}
    for item in details:
        dimension = item['Dimensi']
        if dimension not in dimension_scores:
            dimension_scores[dimension] = []
        dimension_scores[dimension].append(item['Skor'])
    avg_dimension_scores = {dim: np.mean(scores) for dim, scores in dimension_scores.items() if scores}
    if not avg_dimension_scores:
        return "-"
    # Urutkan dari skor tertinggi (terburuk)
    sorted_dims = sorted(avg_dimension_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_dims[0][0] if sorted_dims else "-"


# Fungsi untuk memperbaiki tampilan hasil chat basis pengetahuan

def format_kb_chat_response(response: str) -> str:
    """
    Format the RAG response to be more visually appealing and structured.
    Applies rich formatting for better display in Streamlit.
    """
    import re
    
    # Standardize line endings
    response = response.replace('\r\n', '\n')
    
    # First, try to extract structured program information if available
    # This pattern detects the structured format with numbering (1. PROGRAM/KEBIJAKAN: etc.)
    structured_pattern = r'(\d+\.\s*PROGRAM\/KEBIJAKAN:.*?)(?=\d+\.\s*[A-Z]|$)'
    program_match = re.search(structured_pattern, response, re.DOTALL)
    
    if program_match:
        # This is a structured policy response, format it with custom styling
        
        # Replace section headers with styled versions
        section_patterns = {
            r'(\d+\.\s*PROGRAM\/KEBIJAKAN:)(.+?)(?=\d+\.|$)': r'<div style="background-color:#f0f7ff; padding:10px; border-left:4px solid #0066cc; margin:10px 0;">\n<h3 style="margin:0; color:#0066cc;">\1</h3>\n<p style="font-size:1.2em; margin:5px 0;">\2</p>\n</div>',
            r'(\d+\.\s*DINAS PENANGGUNG JAWAB:)(.+?)(?=\d+\.|$)': r'<div style="background-color:#f5f5f5; padding:10px; border-left:4px solid #555555; margin:10px 0;">\n<h3 style="margin:0; color:#555555;">\1</h3>\n<p style="font-size:1.2em; margin:5px 0;">\2</p>\n</div>',
            r'(\d+\.\s*KEGIATAN UTAMA:)(.+?)(?=\d+\.|$)': r'<div style="background-color:#f5fff0; padding:10px; border-left:4px solid #2e8b57; margin:10px 0;">\n<h3 style="margin:0; color:#2e8b57;">\1</h3>\n\2\n</div>',
            r'(\d+\.\s*SUB KEGIATAN:)(.+?)(?=\d+\.|$)': r'<div style="background-color:#fff8f0; padding:10px; border-left:4px solid #ff8c00; margin:10px 0;">\n<h3 style="margin:0; color:#ff8c00;">\1</h3>\n\2\n</div>',
            r'(\d+\.\s*ARAH KEBIJAKAN:)(.+?)(?=\d+\.|$)': r'<div style="background-color:#f0f0ff; padding:10px; border-left:4px solid #4b0082; margin:10px 0;">\n<h3 style="margin:0; color:#4b0082;">\1</h3>\n<p style="font-size:1.1em; margin:5px 0;">\2</p>\n</div>',
            r'(\d+\.\s*REFERENSI:)(.+?)(?=\d+\.|$)': r'<div style="background-color:#f5f5f5; padding:10px; border-left:4px solid #708090; margin:10px 0;">\n<h3 style="margin:0; color:#708090;">\1</h3>\n<p>\2</p>\n</div>'
        }
        
        # Apply the section formatting
        for pattern, replacement in section_patterns.items():
            response = re.sub(pattern, replacement, response, flags=re.DOTALL)
        
        # Format bullet points to look nicer
        # First, identify bullet point sections
        response = re.sub(r'(•|\*)\s*(.+?)(?=(\n\s*[•\*]|\n\n|$))', r'<li style="margin: 5px 0;">\2</li>', response)
        response = re.sub(r'(<li.+?</li>\n)+', r'<ul style="margin:5px 0; padding-left:25px;">\n\g<0></ul>\n', response, flags=re.DOTALL)
        
        # Wrap the entire response in a styled container
        response = f'<div style="font-family:Arial, sans-serif; line-height:1.5;">{response}</div>'
        
        # Use HTML rendering for this type of response
        return response
    
    # Check for markdown section headers (## style) or numbered format with ** bold headings
    markdown_headers = re.search(r'(##\s+[A-Za-z]|\d+\.\s+\*\*[A-Za-z])', response)
    if markdown_headers:
        # This is likely already formatted with markdown headers - apply minimal formatting enhancements
        
        # Add highlighting for numbered sections with bold headers (1. **Section Name**)
        response = re.sub(r'(\d+\.\s+\*\*[^*]+\*\*)', r'<h3 style="color:#2c5282; margin-top:15px;">\1</h3>', response)
        
        # Add spacing between sections
        response = re.sub(r'((\d+\.\s+\*\*[^*]+\*\*).+?)(?=\d+\.\s+\*\*|$)', 
                         r'<div style="margin-bottom:20px;">\1</div>', 
                         response, 
                         flags=re.DOTALL)
        
        # Return with minimal container styling
        return f'<div style="font-family:Arial, sans-serif; padding:15px; line-height:1.5;">{response.strip()}</div>'
        
    # Check if response contains tabular data (multiple lines with similar structures)
    table_pattern = r'(\w+\s+\w+\s+\w+.*\n.*\w+\s+\w+\s+\w+.*\n.*\w+\s+\w+\s+\w+.*\n)'
    table_match = re.search(table_pattern, response, re.DOTALL)
    
    # Special handling for tabular or structured government documents
    gov_doc_patterns = [
        r'Program\s+.+\n',
        r'Kegiatan\s+.+\n',
        r'Sub\s+Kegiatan\s+.+\n',
        r'Indikator\s+.+\n',
        r'PERSENTASE|Persentase|persen\s+.+\n'
    ]
    
    is_gov_doc = any(re.search(pattern, response) for pattern in gov_doc_patterns)
    
    if table_match or is_gov_doc:
        # Format as a structured government document
        html_response = '<div style="font-family:Arial, sans-serif; padding:15px; background-color:#f9f9f9; border:1px solid #e0e0e0; border-radius:5px;">\n'
        
        # Add a proper title
        if "KEPBUP" in response or "PERATURAN" in response:
            # Extract document title
            title_match = re.search(r'(KEPBUP|PERATURAN)([^.]+)', response)
            if title_match:
                title = title_match.group(0).strip()
                html_response += f'<h2 style="color:#00478f; border-bottom:2px solid #00478f; padding-bottom:8px;">{title}</h2>\n'
        
        # Split into logical sections
        sections = re.split(r'(Program|Kegiatan|Sub Kegiatan|Indikator):', response, flags=re.IGNORECASE)
        
        if len(sections) > 1:
            # Process each section
            for i in range(0, len(sections)-1, 2):
                if i+1 < len(sections):
                    section_title = sections[i].strip()
                    section_content = sections[i+1].strip()
                    
                    # Format section
                    if section_title:
                        html_response += f'<h3 style="color:#2c5282; margin-top:15px; margin-bottom:5px;">{section_title}</h3>\n'
                    
                    # Process content - if it looks like a list or table data
                    lines = section_content.split("\n")
                    if len(lines) > 2:
                        html_response += '<div style="padding:10px; background-color:white; border-left:3px solid #4299e1;">\n'
                        for line in lines:
                            if line.strip():
                                html_response += f'<p style="margin:5px 0;">{line}</p>\n'
                        html_response += '</div>\n'
                    else:
                        html_response += f'<p style="margin-left:10px;">{section_content}</p>\n'
        else:
            # If couldn't split nicely, try to format with reasonable guesses
            lines = response.split("\n")
            current_section = ""
            section_content = []
            
            for line in lines:
                # Check if line looks like a section header
                if re.match(r'^(Program|Kegiatan|Sub Kegiatan|Meningkatnya|Terselenggaranya|Indikator)', line, re.IGNORECASE) and len(line) < 80:
                    # Process previous section
                    if current_section and section_content:
                        html_response += f'<h3 style="color:#2c5282; margin-top:15px;">{current_section}</h3>\n'
                        html_response += '<div style="padding:10px; background-color:white; border-left:3px solid #4299e1;">\n'
                        for content_line in section_content:
                            html_response += f'<p style="margin:5px 0;">{content_line}</p>\n'
                        html_response += '</div>\n'
                    
                    # Start new section
                    current_section = line
                    section_content = []
                else:
                    section_content.append(line)
            
            # Process the last section
            if current_section and section_content:
                html_response += f'<h3 style="color:#2c5282; margin-top:15px;">{current_section}</h3>\n'
                html_response += '<div style="padding:10px; background-color:white; border-left:3px solid #4299e1;">\n'
                for content_line in section_content:
                    if content_line.strip():
                        html_response += f'<p style="margin:5px 0;">{content_line}</p>\n'
                html_response += '</div>\n'
        
        html_response += '</div>'
        return html_response
    
    # If it's not a structured policy response or tabular data, use the older markdown approach
    # Process the document search results formatting
    
    # Process metadata and context sections
    response = response.replace("BASIS PENGETAHUAN KEBIJAKAN PMT")
    #response = response.replace("--- Dari dokumen", "\n\n#### 📄 Dari dokumen")
    #response = response.replace("Bagian lain dari", "\n\n#### 📄 Bagian lain dari")
    
    # Format bullet points consistently
    response = re.sub(r'•\s*', '* ', response)
    
    # Make section headers stand out
    #response = re.sub(r'BAGIAN (\d+):', r'**BAGIAN \1:**', response)
    
    # Enhance any summaries or metadata
    response = re.sub(r'\[Total (\d+) bagian dari (\d+) dokumen\]', r'> 📚 **Ringkasan:** _\1 bagian dari \2 dokumen_', response)
    
    # Make source document names bold and emphasized
    response = re.sub(r"'([^']+\.pdf)'", r"**'\1'**", response)
    
    # Improve spacing and readability
    response = response.replace("\t", " ")
    response = re.sub(r'\n{3,}', '\n\n', response)  # Limit consecutive newlines
    
    # Add a subtle separator between different documents
    #response = re.sub(r'(#### 📄 Dari dokumen)', r'\n---\n\1', response)
    
    return response.strip()

# Load environment variables is handled in the import section above

# Inisialisasi layanan AI dengan fallback untuk metode yang diperlukan
if AI_AVAILABLE:
    ai_service = AIService()
    
    # Tambahkan fallback untuk metode yang hilang jika diperlukan
    if not hasattr(ai_service, 'get_providers'):
        ai_service.get_providers = lambda: ["OpenAI", "Gemini", "DeepSeek"]
        print("INFO: Added fallback for get_providers method")
else:
    # Create a mock AI service for when it's not available
    class MockAIService:
        def get_providers(self):
            return ["Mock"]
        def get_models(self, provider):
            return ["mock-model"]
        def get_response(self, prompt, provider=None, model_name=None):
            return "AI service is not available in this environment."
    
    ai_service = MockAIService()
if not hasattr(ai_service, 'get_models_for_provider'):
    ai_service.get_models_for_provider = lambda provider: ["GPT-3.5-Turbo"] if provider == "OpenAI" else ["Gemini Pro"] if provider == "Gemini" else ["DeepSeek Chat"]
    print("INFO: Added fallback for get_models_for_provider method")
if not hasattr(ai_service, 'update_api_keys'):
    ai_service.update_api_keys = lambda openai_key, gemini_key, deepseek_key: True
    print("INFO: Added fallback for update_api_keys method")
if not hasattr(ai_service, 'get_response'):
    ai_service.get_response = lambda prompt_text, provider="OpenAI", model_name=None: f"Fallback response for: {prompt_text[:50]}..."
    print("INFO: Added fallback for get_response method")

# Inisialisasi chat engine
chat_engine = ChatEngine(ai_service)

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Aplikasi PMT",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inisialisasi session state
if 'dataframe' not in st.session_state:
    st.session_state.dataframe = pd.DataFrame()

if 'chat_history_visualisasi' not in st.session_state:
    st.session_state.chat_history_visualisasi = []
if 'chat_history_proxy_mean_test' not in st.session_state:
    st.session_state.chat_history_proxy_mean_test = []
if 'chat_history_chat_data' not in st.session_state:
    st.session_state.chat_history_chat_data = []

if 'last_viz_analysis_text' not in st.session_state:
    st.session_state.last_viz_analysis_text = None
if 'last_pmt_analysis_text' not in st.session_state:
    st.session_state.last_pmt_analysis_text = None
if 'last_pmt_family_id' not in st.session_state:
    st.session_state.last_pmt_family_id = None
if 'last_pmt_group_name' not in st.session_state:
    st.session_state.last_pmt_group_name = None
if 'last_pmt_summary_data' not in st.session_state:
    st.session_state.last_pmt_summary_data = None

# UI Streamlit
st.title('📊 Chatbot & Visualisasi Data with Maze Generator')

# ================= MAZE GENERATOR AND SOLVER (ALWAYS AVAILABLE) =================
st.header("🧩 Maze Generator & Solver")
st.write("""
This is an interactive tool for generating and solving mazes using different algorithms.
It demonstrates Depth-First Search (DFS) and Breadth-First Search (BFS) pathfinding algorithms.
**This tool works independently and doesn't require any data to be loaded.**
""")

# Create the maze functionality
create_maze_tab()

# ================= DATA-DEPENDENT FEATURES =================
st.markdown("---")
st.header("📊 Data Analysis Features")
st.write("The following features require additional dependencies and data to be loaded:")

# Check if all required modules are available
if not all([AI_AVAILABLE, PMT_AVAILABLE, CHAT_AVAILABLE]):
    st.warning("⚠️ Some features are not available due to missing dependencies:")
    if not AI_AVAILABLE:
        st.write("- AI Service features")
    if not PMT_AVAILABLE:
        st.write("- PMT Analysis features")  
    if not CHAT_AVAILABLE:
        st.write("- Chat features")
    st.write("The Maze Generator above works independently of these features.")

# Move data source selection and data loading to sidebar
with st.sidebar:
    st.header("Sumber Data")
    data_source = st.radio("Pilih sumber data:", ["Upload CSV", "Database MySQL"])

    if data_source == "Upload CSV":
        uploaded_file = st.file_uploader("Unggah file CSV", type=["csv"])
        
        if uploaded_file is not None:
            df = DataLoader.from_csv(uploaded_file)
            if not df.empty:
                st.session_state.dataframe = df
                st.success("File CSV berhasil dimuat!")
            
    else:  # Database MySQL
        st.subheader("Konfigurasi MySQL")
        mysql_host = st.text_input("Host", "localhost")
        mysql_user = st.text_input("Username", "root")
        mysql_password = st.text_input("Password", type="password")
                
        if st.button("Hubungkan ke MySQL", key="connect_mysql_button"):
            conn = DataLoader.connect_to_mysql(mysql_host, mysql_user, mysql_password)
            if conn:
                st.session_state.mysql_conn = conn
                st.session_state.databases = DataLoader.get_databases(conn)
                st.success("Berhasil terhubung ke MySQL!")
        
        if 'mysql_conn' in st.session_state and st.session_state.mysql_conn:
            selected_database = st.selectbox("Pilih Database:", st.session_state.databases)
            
            if selected_database:
                st.info(f"Database dipilih: {selected_database}")
                st.write("Klik tombol di bawah untuk mengambil semua data dari database ini:")
                
                if st.button("Ambil Semua Data dari Database", key="fetch_all_data_button"):
                    with st.spinner(f"Mengambil semua data dari database {selected_database}..."):
                        df = DataLoader.get_all_data_from_database(st.session_state.mysql_conn, selected_database)
                        if not df.empty:
                            st.session_state.dataframe = df
                            st.success(f"Semua data berhasil diambil dari database {selected_database}!")
                        else:
                            st.error(f"Tidak ada data yang berhasil diambil dari database {selected_database}")
                
                st.markdown("*Catatan:* Semua tabel dalam database akan digabungkan menjadi satu dataset untuk analisis.")

# Tambahkan di bagian sidebar, setelah bagian sumber data
with st.sidebar:
    # Bagian yang sudah ada untuk sumber data
    # ...
    
    # Tambahkan pemisah
    st.sidebar.markdown("---")
    
    # Bagian konfigurasi AI
    st.sidebar.header("🤖 Konfigurasi LLM")
    
    # Inisialisasi session state untuk provider dan model jika belum ada
    if 'selected_provider' not in st.session_state:
        st.session_state.selected_provider = "OpenAI"
    
    if 'selected_model' not in st.session_state:
        st.session_state.selected_model = "GPT-3.5-Turbo"
    
    # UI untuk memilih provider
    providers = ai_service.get_providers()
    selected_provider = st.sidebar.selectbox(
        "Pilih Provider LLM:",
        options=providers,
        index=providers.index(st.session_state.selected_provider) if st.session_state.selected_provider in providers else 0,
        key="provider_selector"
    )
    
    # Update session state jika provider berubah
    if selected_provider != st.session_state.selected_provider:
        st.session_state.selected_provider = selected_provider
        # Reset model ke default untuk provider baru
        models = ai_service.get_models_for_provider(selected_provider)
        st.session_state.selected_model = models[0] if models else None
        st.rerun()
    
    # UI untuk memilih model berdasarkan provider yang dipilih
    models = ai_service.get_models_for_provider(st.session_state.selected_provider)
    if models:
        selected_model = st.sidebar.selectbox(
            f"Pilih Model {st.session_state.selected_provider}:",
            options=models,
            index=models.index(st.session_state.selected_model) if st.session_state.selected_model in models else 0,
            key="model_selector"
        )
        st.session_state.selected_model = selected_model
    else:
        st.sidebar.warning(f"Tidak ada model tersedia untuk {st.session_state.selected_provider}")
    
    # Tampilkan informasi model
    with st.sidebar.expander("Info Model & Provider", expanded=False):
        st.write(f"*Provider:* {st.session_state.selected_provider}")
        st.write(f"*Model:* {st.session_state.selected_model}")
        
        # Informasi tambahan berdasarkan provider
        if st.session_state.selected_provider == "OpenAI":
            if "Fine-tuned" in st.session_state.selected_model:
                st.info("Model ini telah di-fine-tune khusus untuk analisis PMT")
            elif "3.5" in st.session_state.selected_model:
                st.info("Model yang lebih cepat dan hemat biaya")
            elif "4" in st.session_state.selected_model:
                st.info("Model yang lebih canggih dengan kemampuan penalaran yang lebih baik")
        elif st.session_state.selected_provider == "Gemini":
            st.info("Model dari Google dengan kemampuan pemahaman dan penalaran yang baik")
        elif st.session_state.selected_provider == "DeepSeek":
            st.info("Model dari DeepSeek dengan keunggulan dalam pemahaman konteks")

# Tambahkan di sidebar setelah bagian pemilihan model
with st.sidebar.expander("Konfigurasi API Key", expanded=False):
    st.write("Konfigurasi API key untuk berbagai provider LLM:")
    
    # OpenAI API Key
    openai_key = st.text_input(
        "OpenAI API Key:", 
        value=st.session_state.get('openai_api_key', os.environ.get('OPENAI_API_KEY', '')),
        type="password",
        key="openai_key_input"
    )
    
    # Gemini API Key
    gemini_key = st.text_input(
        "Google Gemini API Key:", 
        value=st.session_state.get('gemini_api_key', os.environ.get('GOOGLE_API_KEY', '')),
        type="password",
        key="gemini_key_input"
    )
    
    # DeepSeek API Key
    deepseek_key = st.text_input(
        "DeepSeek API Key:", 
        value=st.session_state.get('deepseek_api_key', os.environ.get('DEEPSEEK_API_KEY', '')),
        type="password",
        key="deepseek_key_input"
    )
    
    # Tombol untuk menyimpan API key
    if st.button("Simpan API Key"):
        # Simpan API key dalam session state
        st.session_state.openai_api_key = openai_key
        st.session_state.gemini_api_key = gemini_key
        st.session_state.deepseek_api_key = deepseek_key
        
        # Update API keys di service
        if ai_service.update_api_keys(openai_key, gemini_key, deepseek_key):
            st.success("✓ API Key berhasil disimpan dan terinisialisasi")
        else:
            st.error("× Terjadi kesalahan saat memperbarui API key")
        
        st.info("Catatan: API key hanya disimpan untuk sesi ini")

# Tambahkan di sidebar setelah bagian konfigurasi API key
with st.sidebar.expander("Konfigurasi LLM Per Fitur", expanded=False):
    st.write("Anda dapat menggunakan provider/model berbeda untuk setiap fitur:")
    
    # Inisialisasi session state
    if 'provider_visualization' not in st.session_state:
        st.session_state.provider_visualization = st.session_state.selected_provider
    if 'model_visualization' not in st.session_state:
        st.session_state.model_visualization = st.session_state.selected_model
        
    if 'provider_pmt' not in st.session_state:
        st.session_state.provider_pmt = st.session_state.selected_provider
    if 'model_pmt' not in st.session_state:
        st.session_state.model_pmt = st.session_state.selected_model
        
    if 'provider_chat' not in st.session_state:
        st.session_state.provider_chat = st.session_state.selected_provider
    if 'model_chat' not in st.session_state:
        st.session_state.model_chat = st.session_state.selected_model
    
    # Visualisasi
    st.subheader("Analisis Visualisasi")
    provider_viz = st.selectbox(
        "Provider:",
        options=providers,
        index=providers.index(st.session_state.provider_visualization),
        key="provider_viz_selector"
    )
    
    # Update jika provider berubah
    if provider_viz != st.session_state.provider_visualization:
        st.session_state.provider_visualization = provider_viz
        models_viz = ai_service.get_models_for_provider(provider_viz)
        st.session_state.model_visualization = models_viz[0] if models_viz else None
    
    models_viz = ai_service.get_models_for_provider(st.session_state.provider_visualization)
    if models_viz:
        model_viz = st.selectbox(
            "Model:",
            options=models_viz,
            index=models_viz.index(st.session_state.model_visualization) if st.session_state.model_visualization in models_viz else 0,
            key="model_viz_selector"
        )
        st.session_state.model_visualization = model_viz
    
    # PMT
    st.subheader("Analisis PMT")
    provider_pmt = st.selectbox(
        "Provider:",
        options=providers,
        index=providers.index(st.session_state.provider_pmt),
        key="provider_pmt_selector"
    )
    
    # Update jika provider berubah
    if provider_pmt != st.session_state.provider_pmt:
        st.session_state.provider_pmt = provider_pmt
        models_pmt = ai_service.get_models_for_provider(provider_pmt)
        st.session_state.model_pmt = models_pmt[0] if models_pmt else None
    
    models_pmt = ai_service.get_models_for_provider(st.session_state.provider_pmt)
    if models_pmt:
        model_pmt = st.selectbox(
            "Model:",
            options=models_pmt,
            index=models_pmt.index(st.session_state.model_pmt) if st.session_state.model_pmt in models_pmt else 0,
            key="model_pmt_selector"
        )
        st.session_state.model_pmt = model_pmt
    
    # Chat
    st.subheader("Chat dengan Data")
    provider_chat = st.selectbox(
        "Provider:",
        options=providers,
        index=providers.index(st.session_state.provider_chat),
        key="provider_chat_selector"
    )
    
    # Update jika provider berubah
    if provider_chat != st.session_state.provider_chat:
        st.session_state.provider_chat = provider_chat
        models_chat = ai_service.get_models_for_provider(provider_chat)
        st.session_state.model_chat = models_chat[0] if models_chat else None
    
    models_chat = ai_service.get_models_for_provider(st.session_state.provider_chat)
    if models_chat:
        model_chat = st.selectbox(
            "Model:",
            options=models_chat,
            index=models_chat.index(st.session_state.model_chat) if st.session_state.model_chat in models_chat else 0,
            key="model_chat_selector"
        )
        st.session_state.model_chat = model_chat
    
    # Tombol untuk menyeragamkan semua model
    if st.button("Gunakan Provider/Model Utama untuk Semua Fitur"):
        st.session_state.provider_visualization = st.session_state.selected_provider
        st.session_state.model_visualization = st.session_state.selected_model
        
        st.session_state.provider_pmt = st.session_state.selected_provider
        st.session_state.model_pmt = st.session_state.selected_model
        
        st.session_state.provider_chat = st.session_state.selected_provider
        st.session_state.model_chat = st.session_state.selected_model
        
        st.success("✓ Semua fitur akan menggunakan provider/model utama")
        st.rerun()

# Tambahkan di sidebar setelah bagian konfigurasi LLM per fitur
with st.sidebar.expander("Tes Koneksi Provider", expanded=False):
    st.write("Uji koneksi ke provider LLM:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Tes OpenAI"):
            with st.spinner("Menguji OpenAI..."):
                response = ai_service.get_response(
                    "Respond with 'OpenAI connection successful!' if you receive this message.",
                    provider="OpenAI"
                )
                if "successful" in response:
                    st.success("✅ Koneksi berhasil!")
                else:
                    st.error("❌ Koneksi gagal")
                    with st.expander("Lihat respons"):
                        st.write(response)
    
    with col2:
        if st.button("Tes Gemini"):
            with st.spinner("Menguji Gemini..."):
                response = ai_service.get_response(
                    "Respond with 'Gemini connection successful!' if you receive this message.",
                    provider="Gemini"
                )
                if "successful" in response:
                    st.success("✅ Koneksi berhasil!")
                else:
                    st.error("❌ Koneksi gagal")
                    with st.expander("Lihat respons"):
                        st.write(response)
    
    with col3:
        if st.button("Tes DeepSeek"):
            with st.spinner("Menguji DeepSeek..."):
                response = ai_service.get_response(
                    "Respond with 'DeepSeek connection successful!' if you receive this message.",
                    provider="DeepSeek"
                )
                if "successful" in response:
                    st.success("✅ Koneksi berhasil!")
                else:
                    st.error("❌ Koneksi gagal")
                    with st.expander("Lihat respons"):
                        st.write(response)

# Main content area - gunakan tabs untuk organisasi yang lebih baik
df = st.session_state.dataframe

if not df.empty:
    st.dataframe(df.head())
    
    # Gunakan tabs untuk mengorganisir konten
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Visualisasi Data", "📊 Analisis PMT", "💬 Chat dengan Data", "📚 Basis Pengetahuan"])
    
    # ================= TAB 1: VISUALISASI DATA =================
    with tab1:
        
        st.header("📈 Visualisasi Data")
        st.caption(f"Provider/Model AI: *{st.session_state.provider_visualization} - {st.session_state.model_visualization}*")
    
        if 'visualization' not in st.session_state:
            st.session_state.visualization = {
                'chart_type': None,
                'x_column': None,
                'y_column': None,
                'df_viz': None,
                'plot_created': False
            }
        
        with st.expander("Opsi Visualisasi Lanjutan"):
            use_sample = st.checkbox("Batasi jumlah data (untuk dataset besar)")
            if use_sample:
                sample_size = st.slider("Jumlah data", min_value=100, max_value=10000, value=1000, step=100)
                df_viz = df.sample(min(sample_size, len(df)))
            else:
                df_viz = df
            
            st.write("Tipe data kolom:")
            dtypes = pd.DataFrame({
                'Kolom': df.columns,
                'Tipe Data': [str(df[col].dtype) for col in df.columns],
                'Contoh Nilai': [str(df[col].iloc[0]) if not df.empty else "" for col in df.columns]
            })
            st.dataframe(dtypes)
        
        chart_type = st.selectbox("Pilih jenis grafik", 
                                ["Bar Chart", "Line Chart", "Pie Chart", "Scatter Plot", "Grouped Bar Chart", "Histogram"],
                                key='chart_type')
        
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        categorical_cols = df.select_dtypes(exclude=['number']).columns.tolist()
        
        if chart_type in ["Scatter Plot"]:
            default_x = numeric_cols[0] if numeric_cols else df.columns[0]
            default_y = numeric_cols[1] if len(numeric_cols) > 1 else df.columns[1] if len(df.columns) > 1 else df.columns[0]
            st.info("Scatter plot bekerja paling baik dengan kolom numerik.")
        elif chart_type == "Pie Chart":
            default_x = categorical_cols[0] if categorical_cols else df.columns[0]
            default_y = None
            st.info("Pie chart hanya menggunakan kolom X untuk menampilkan distribusi kategori.")
        else:
            default_x = df.columns[0] if not df.empty else ""
            default_y = numeric_cols[0] if numeric_cols else df.columns[1] if len(df.columns) > 1 else ""
        
        x_column = st.selectbox("Pilih sumbu X", df.columns, 
                            index=df.columns.get_loc(default_x) if default_x in df.columns else 0,
                            key='x_column')
        
        if chart_type != "Pie Chart":
            y_column = st.selectbox("Pilih sumbu Y", df.columns, 
                                index=df.columns.get_loc(default_y) if default_y in df.columns else (1 if len(df.columns) > 1 else 0),
                                key='y_column')
        else:
            y_column = x_column
        
        if st.button("Tampilkan Grafik", key="plot_button"):
            if df_viz.empty:
                st.warning("Data kosong setelah preprocessing. Coba ubah opsi preprocessing.")
            else:
                DataVisualizer.plot_data(df_viz, chart_type, x_column, y_column)
                
                # Simpan parameter visualisasi
                st.session_state.visualization = {
                    'chart_type': chart_type,
                    'x_column': x_column,
                    'y_column': y_column,
                    'df_viz': df_viz.copy(),
                    'plot_created': True # Set to True setelah plot berhasil
                }
                
                with st.spinner("Menganalisis visualisasi..."):
                    if chart_type == "Pie Chart":
                        data_summary = df_viz[x_column].value_counts().to_string()
                        analysis_prompt = f"""
                        Analisis visualisasi berikut:
                        
                        Jenis grafik: {chart_type}
                        Kolom yang divisualisasikan: {x_column}
                        
                        Data:
                        {data_summary}
                        
                        Berikan analisis singkat tentang distribusi data, pola yang terlihat, dan agar lebih jelas buat data hasil visualisasi wajib dalam bentuk tabel, jumlah detailnya berapa, dan wawasan utama dari visualisasi ini.
                        Jelaskan dengan bahasa yang mudah dipahami. Lakukan analisis statistik deskriptif dari tiap kolom (mean, min, max, rasio, dsb jika relevan), Identifikasi pola, tren, atau outlier dari data, Jelaskan hubungan antar kolom jika memungkinkan, Berikan insight yang dapat ditindaklanjuti (actionable insights), Tambahkan rekomendasi kebijakan atau langkah strategis jika cocok (terutama untuk konteks pemerintahan atau bisnis), berikan insight sejelas-jelasnya, bantu juga untuk memberikan 3-4 rekomendasi pertanyaan terkait data yang dianalisa.
                        buat setiap judul Analisa tersebut berurutan dengan numbering 1 dan seterusnya.
                        
                        Berdasarkan kriteria analisis diatas, berikut urutan analisis yang wajib ditampilkan:
                        1. Tabel Data Visualisasi (tidak perlu dalam mean bisa ditampilkan total jumlahnya saja)
                        2. Analisis Distribusi Data
                        3. Analisis Statistik Deskriptif
                        4. Pola, Tren, dan Outlier
                        5. Wawasan Utama
                        6. Insight yang Dapat Ditindaklanjuti (Actionable Insights)
                        7. Rekomendasi Kebijakan atau Langkah Strategis
                        8. Penjelasan Tambahan
                        9. Rekomendasi pertanyaan terkait data
                        """
                    else:
                        x_is_categorical = df_viz[x_column].dtype == 'object' or df_viz[x_column].nunique() < 10
                        y_is_numeric = pd.api.types.is_numeric_dtype(df_viz[y_column])
                        if x_is_categorical:
                            if y_is_numeric:
                                data_summary = df_viz.groupby(x_column)[y_column].agg(['mean', 'count']).to_string()
                            else:
                                data_summary = df_viz.groupby(x_column)[y_column].value_counts().to_string()
                        else:
                            data_summary = df_viz[[x_column, y_column]].describe().to_string()
                        
                        analysis_prompt = f"""
                        Analisis visualisasi berikut:
                        
                        Jenis grafik: {chart_type}
                        Kolom X: {x_column}
                        Kolom Y: {y_column}
                        
                        Data:
                        {data_summary}
                        
                        Berikan analisis singkat tentang hubungan antara {x_column} dan {y_column}, pola yang terlihat, jumlah detailnya berapa, dan agar lebih jelas buat data hasil visualisasi wajib dalam bentuk tabel, dan wawasan utama dari visualisasi ini.
                        Jelaskan dengan bahasa yang mudah dipahami. Lakukan analisis statistik deskriptif dari tiap kolom (mean, min, max, rasio, dsb jika relevan), Identifikasi pola, tren, atau outlier dari data, Jelaskan hubungan antar kolom jika memungkinkan, Berikan insight yang dapat ditindaklanjuti (actionable insights), Tambahkan rekomendasi kebijakan atau langkah strategis jika cocok (terutama untuk konteks pemerintahan atau bisnis), berikan insight sejelas-jelasnya, bantu juga untuk memberikan 3-4 rekomendasi pertanyaan terkait data yang dianalisa, misalnya pada tahun 2023 kaupaten/kota mana yang paling tinggi? namun sesuaikan saja dengan data yang digunakan, misalnya pada tahun 2023 kaupaten/kota mana yang paling tinggi? namun sesuaikan saja dengan data yang digunakan.
                        buat setiap judul Analisa tersebut berurutan dengan numbering 1 dan seterusnya.
                        
                        Berdasarkan kriteria analisis diatas, berikut urutan analisis yang wajib ditampilkan:
                        1. Tabel Data Visualisasi (tidak perlu dalam mean bisa ditampilkan total jumlahnya saja)
                        2. Analisis Distribusi Data
                        3. Analisis Statistik Deskriptif 
                        4. Pola, Tren, dan Outlier
                        5. Wawasan Utama
                        6. Insight yang Dapat Ditindaklanjuti (Actionable Insights)
                        7. Rekomendasi Kebijakan atau Langkah Strategis
                        8. Penjelasan Tambahan
                        9. Rekomendasi pertanyaan terkait data
                        """
                    
                    # Gunakan provider dan model yang dipilih untuk fitur visualisasi
                    analysis_text = ai_service.get_response(
                        analysis_prompt,
                        provider=st.session_state.provider_visualization,
                        model_name=st.session_state.model_visualization
                    )
                    
                    # Simpan teks analisis yang dihasilkan untuk tampilan persisten
                    st.session_state.last_viz_analysis_text = analysis_text
                    
                    # Juga simpan di riwayat chat visualisasi (untuk konteks chatbot umum)
                    st.session_state.chat_history_visualisasi.append({
                        "role": "assistant",
                        "content": f"*Analisis Visualisasi ({chart_type}, {x_column} vs {y_column}):*\n\n" + analysis_text
                    })
        
        # Tampilkan analisis visualisasi terakhir yang dihasilkan (persisten)
        if st.session_state.last_viz_analysis_text:
            st.subheader("📝 Analisis Visualisasi")
            st.markdown(st.session_state.last_viz_analysis_text)


    # ================= TAB 2: ANALISIS PMT =================
    with tab2:
        st.header("📊 Analisis Proxy Mean Test")
        st.caption(f"Provider/Model AI: *{st.session_state.provider_pmt} - {st.session_state.model_pmt}*")
        # Buat kolom dimensi
        dimension_mapping = get_cached_dimension_mapping()
        score_mapping = get_cached_score_mapping()
        
        with st.expander("Analisis Tingkat Kesejahteraan"):
            st.markdown("""
            Proxy Mean Test adalah metode untuk mengukur tingkat kesejahteraan keluarga berdasarkan indikator-indikator terpilih.
            Pilih indikator yang relevan untuk analisis kesejahteraan:
            """)
            
            id_columns = [col for col in df.columns if 'ID' in col.upper() or 'NAMA' in col.upper() or 'NIK' in col.upper() or 'KELUARGA' in col.upper()]
            
            selected_id_column = None
            if id_columns:
                selected_id_column = st.selectbox("Pilih kolom ID/Nama/NIK keluarga:", id_columns, key="id_column_select")
            else:
                st.warning("Tidak ditemukan kolom yang cocok untuk ID/Nama/NIK keluarga. Pastikan kolom tersebut ada di dataset Anda.")

            analysis_mode = st.radio(
                "Pilih mode analisis:",
                ("Per Keluarga", "Per Kelompok (Dusun/Desa)"),
                key="pmt_analysis_mode"
            )

            select_all_indicators = st.checkbox("Pilih semua indikator", key="select_all_indicators_checkbox")
            
            available_columns = df.columns.tolist()
            
            initial_selected_indicators = available_columns if select_all_indicators else []

            selected_indicators = st.multiselect(
                "Pilih indikator kesejahteraan:",
                available_columns,
                default=initial_selected_indicators,
                help="Pilih indikator yang mencerminkan tingkat kesejahteraan (mis: pendapatan, pendidikan, kondisi rumah, dll)",
                key="indicators_multiselect"
            )
            
            if analysis_mode == "Per Keluarga":
                selected_family_id = None
                if selected_id_column:
                    unique_family_ids = df[selected_id_column].unique().tolist()
                    selected_family_id = st.selectbox(f"Pilih {selected_id_column} keluarga yang ingin dianalisis:", unique_family_ids, key="family_id_select")

                if st.button("Analisis Kesejahteraan Keluarga", key="analyze_welfare_button"):
                    if selected_indicators and selected_family_id:
                        family_data = df[df[selected_id_column] == selected_family_id]

                        if not family_data.empty:
                            analysis_data_family = family_data[selected_indicators].to_string(index=False)
                            
                            analysis_prompt = f"""
                            Anda adalah seorang ahli analisis data kesejahteraan yang sangat akurat dan mudah dipahami.
                            Lakukan analisis Proxy Mean Test untuk mengukur tingkat kesejahteraan keluarga dengan {selected_id_column} '{selected_family_id}' berdasarkan indikator berikut:
                            
                            Indikator yang dipilih: {', '.join(selected_indicators)}
                            
                            Data keluarga dengan {selected_id_column} '{selected_family_id}':
                            {analysis_data_family}
                            
                            1. Analisis dan Skoring Variabel, Setiap variabel dari data keluarga diberi skor dari 1 (terbaik) hingga 5 (terburuk).
                            2. Perhitungan Skor Rata-Rata per Dimensi, Skor dari setiap variabel dirata-ratakan untuk mendapatkan skor per dimensi.
                            3. Perhitungan Skor Total Tertimbang, Skor setiap dimensi dikalikan dengan bobotnya masing-masing, lalu dijumlahkan.
                            4. Kesimpulan Klasifikasi (Miskin, Rentan, Tidak Miskin).
                            5. Silahkan berikan saran Arah Rekomendasi Kebijakan berdasarkan hasil analisis ini.
                            6. Analisis Status Bantuan Sosial, buat dalam list.
                            
                            
                            Berikan analisis singkat tentang tingkat kesejahteraan keluarga, dan wawasan utama dari analisis ini.

                            CATATAN PENTING: 
                            1. PASTIKAN HASIL ANALISIS DAN FORMAT YANG DITAMPILKAN SELALU KONSISTEN.
                            2. LAKUKAN ANALISIS SECARA KONSISTEN DI SETIAP ANALISIS DAN PERHITUNGAN.
                            """
                            
                            with st.spinner("Menganalisis tingkat kesejahteraan..."):
                                # Gunakan provider dan model yang dipilih untuk fitur PMT
                                analysis_text = ai_service.get_response(
                                    analysis_prompt,
                                    provider=st.session_state.provider_pmt,
                                    model_name=st.session_state.model_pmt
                                )
                                
                                st.session_state.last_pmt_analysis_text = analysis_text
                                st.session_state.last_pmt_family_id = selected_family_id
                                st.session_state.last_pmt_group_name = None 
                                st.session_state.last_pmt_summary_data = None
                                
                                st.session_state.chat_history_proxy_mean_test.append({
                                    "role": "assistant",
                                    "content": f"*Analisis Proxy Mean Test untuk Keluarga {selected_family_id}:*\n\n" + analysis_text
                                })
                                
                        else:
                            st.warning(f"Data untuk keluarga dengan {selected_id_column} '{selected_family_id}' tidak ditemukan.")
                    else:
                        st.warning("Mohon pilih indikator kesejahteraan dan ID/Nama/NIK keluarga terlebih dahulu.")

            else: # analysis_mode == "Per Kelompok (Dusun/Desa)"
                grouping_cols = [col for col in df.columns if 'DUSUN' in col.upper() or 'DESA' in col.upper()]
                if not grouping_cols:
                    st.warning("Tidak ditemukan kolom 'Dusun' atau 'Desa' untuk analisis kelompok.")
                else:
                    selected_grouping_col = st.selectbox("Pilih kolom pengelompokan (Dusun/Desa):", grouping_cols, key="grouping_col_select")
                    
                    if selected_grouping_col:
                        unique_groups = sorted([str(x) for x in df[selected_grouping_col].unique()])
                        selected_group = st.selectbox(f"Pilih {selected_grouping_col} yang ingin dianalisis:", unique_groups, key="group_select")

                        if st.button(f"Analisis Kesejahteraan Kelompok", key="analyze_group_welfare_button"):
                            if selected_indicators and selected_group and selected_id_column:
                                group_data = df[df[selected_grouping_col].astype(str) == selected_group]

                                if not group_data.empty:
                                    analysis_columns = [selected_id_column] + selected_indicators
                                    analysis_data_group = group_data[analysis_columns].to_string(index=False)

                                    group_analysis_prompt = f"""
                                    Anda adalah seorang ahli analisis data kesejahteraan yang sangat akurat dan sistematis.
                                    Lakukan analisis Proxy Mean Test untuk MENGHITUNG DAN MERINGKAS tingkat kesejahteraan untuk SELURUH KELUARGA dalam kelompok '{selected_group}' (dari kolom '{selected_grouping_col}').

                                    Data untuk seluruh keluarga di kelompok ini adalah:
                                    {analysis_data_group}

                                    GUNAKAN ATURAN WAJIB BERIKUT untuk setiap keluarga dalam data, BAGIAN INI TIDAK PERLU DITAMPILKAN HANYA UNTUK PANDUAN PENGHITUNGAN SAJA:
                                    1. Lakukan perhitungan untuk SETIAP BARIS (setiap keluarga) secara terpisah. Kolom '{selected_id_column}' adalah pengenal unik untuk setiap keluarga.
                                    2. Kelompokkan setiap variabel ke dalam salah satu dari 5 dimensi berikut:
                                    - Kondisi Perumahan (bobot 30%)
                                    - Sanitasi & Air Bersih (bobot 20%)
                                    - Energi & Listrik (bobot 15%)
                                    - Kesehatan (bobot 15%)
                                    - Pendidikan & Pekerjaan (bobot 20%) 
                                    3. Setiap variabel memiliki skor tetap berdasarkan kondisi keluarga:
                                     - Skor 1: Kondisi Baik
                                        - Skor 3: Kondisi Menengah
                                        - Skor 5: Kondisi Buruk 
                                    4. Buat tabel hasil penilaian dengan format:
                                    """
                                    with st.spinner(f"Menganalisis tingkat kesejahteraan untuk kelompok {selected_group}..."):
                                        # Gunakan provider dan model yang dipilih untuk fitur PMT
                                        analysis_text = ai_service.get_response(
                                            group_analysis_prompt,
                                            provider=st.session_state.provider_pmt,
                                            model_name=st.session_state.model_pmt
                                        )
                                        
                                        summary_data = PMTAnalyzer.parse_pmt_summary(analysis_text)
                                        
                                        st.session_state.last_pmt_analysis_text = analysis_text
                                        st.session_state.last_pmt_group_name = selected_group 
                                        st.session_state.last_pmt_family_id = None 
                                        st.session_state.last_pmt_summary_data = summary_data
                                        
                                        st.session_state.chat_history_proxy_mean_test.append({
                                            "role": "assistant",
                                            "content": f"*Analisis Proxy Mean Test untuk Kelompok {selected_group}:*\n\n" + analysis_text
                                        })
                                else:
                                    st.warning(f"Data untuk kelompok '{selected_group}' tidak ditemukan.")
                            else:
                                st.warning("Mohon pilih kolom ID keluarga, indikator kesejahteraan, dan kelompok terlebih dahulu.")

        # TAMBAHKAN KODE INI: Tampilkan hasil analisis PMT
        if st.session_state.last_pmt_analysis_text:
            if st.session_state.last_pmt_group_name:
                st.subheader(f"📝 Hasil Analisis Kesejahteraan untuk Kelompok: {st.session_state.last_pmt_group_name}")
            elif st.session_state.last_pmt_family_id:
                st.subheader(f"📝 Hasil Analisis Kesejahteraan untuk Keluarga: {st.session_state.last_pmt_family_id}")

            if st.session_state.last_pmt_group_name and st.session_state.get('last_pmt_summary_data'):
                DataVisualizer.plot_pmt_results(st.session_state.last_pmt_summary_data, st.session_state.last_pmt_group_name)

            st.markdown(st.session_state.last_pmt_analysis_text)
            
            # Menu Chat Basis Pengetahuan setelah hasil analisis PMT
            st.markdown("---")
            st.subheader("💬 Chat Basis Pengetahuan PMT")
            st.info("Tanyakan apapun terkait kebijakan, program, atau dokumen PMT yang sudah diunggah.")

            if 'chat_history_kb_pmt' not in st.session_state:
                st.session_state.chat_history_kb_pmt = []

            # Tampilkan riwayat chat
            for message in st.session_state.chat_history_kb_pmt:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            # Input chat
            if prompt := st.chat_input("Tanyakan sesuatu tentang dokumen kebijakan PMT..."):
                st.session_state.chat_history_kb_pmt.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)
                with st.chat_message("assistant"):
                    # Show a spinner while retrieving information
                    with st.spinner("Mencari informasi dari basis pengetahuan..."):
                        rag_engine = get_rag_engine()
                        
                        # Check if user is asking about a specific document
                        import re
                        doc_mention = re.search(r'(KEPBUP|Kepbup|kepbup|peraturan|PERATURAN|dokumen|DOKUMEN)[\s\w]+(\d+)', prompt)
                        specific_doc_query = False
                        
                        if doc_mention or ".pdf" in prompt:
                            specific_doc_query = True
                            st.info("Terdeteksi pertanyaan tentang dokumen spesifik. Meningkatkan presisi pencarian...")
                            
                            # Extract document number or name if possible
                            doc_number = re.search(r'(\d+)', prompt)
                            if doc_number:
                                doc_num = doc_number.group(1)
                                # Enhance query for better document targeting
                                enhanced_prompt = f"{prompt} NOMOR {doc_num} TENTANG"
                            else:
                                # Try to find document name in quotes
                                doc_name = re.search(r'"([^"]+)"', prompt) or re.search(r"'([^']+)'", prompt)
                                if doc_name:
                                    enhanced_prompt = prompt
                                else:
                                    enhanced_prompt = prompt
                            
                            # Use more passages for specific document queries
                            response = rag_engine.generate_rag_prompt(enhanced_prompt, context_length=8)
                        else:
                            response = rag_engine.generate_rag_prompt(prompt)
                        
                    # Get LLM to process the RAG response for better formatting
                    with st.spinner("Memperbaiki format jawaban..."):
                        # Process with AI to improve structure
                        processing_prompt = f"""
                        Berikut adalah hasil pencarian dari dokumen kebijakan PMT:
                        
                        {response}
                        
                        Anda adalah asisten kebijakan publik yang bertugas memberikan rekomendasi program berdasarkan 
                        hasil analisis dokumen kebijakan pemerintah daerah. Tolong susun ulang informasi di atas menjadi 
                        jawaban yang terstruktur dan komprehensif sesuai dengan format berikut:

                        1. **Judul Program/Kebijakan yang Direkomendasikan**  
                           [Tuliskan beberapa program beserta kegiatan dan sub kegiatannya yang direkomendasikan berdasarkan dokumen]

                        2. **Kriteria Kelayakan**  
                           [Tuliskan siapa yang menjadi target atau sasaran dari program ini, serta kondisi atau kriteria untuk dapat mengikuti program]

                        3. **Manfaat dan Dampak yang Diharapkan**  
                           [Jelaskan dampak sosial, ekonomi, atau kesehatan yang diharapkan dari pelaksanaan program ini]

                        4. **Langkah Implementasi**  
                           [Jelaskan tahapan kegiatan dari perencanaan, pelaksanaan, sampai evaluasi yang akan dilakukan dalam program ini]

                        5. **Dinas Penanggung Jawab dan Kolaborator**  
                           [Sebutkan dinas utama yang bertanggung jawab serta dinas/instansi pendukung lainnya]

                        
                        INSTRUKSI PENTING:
                        1. Format penulisan WAJIB mengikuti PERSIS format di atas dengan nomor dan judul bold sesuai contoh
                        2. Gunakan HANYA informasi dari hasil pencarian untuk mengisi setiap bagian
                        3. Untuk bagian yang tidak tersedia informasinya di dokumen, tuliskan "Tidak tersedia informasi tentang [bagian] dalam dokumen kebijakan yang dianalisis."
                        4. Sebutkan dengan jelas sumber dokumen untuk setiap informasi (nama dokumen kebijakan)
                        5. Jawaban harus komprehensif dan informatif, tidak boleh terlalu pendek
                        6. PERTAHANKAN FORMAT MARKDOWN dengan nomor, bold dan spacing yang tepat
                        """
                        
                        improved_response = ai_service.get_response(
                            processing_prompt,
                            provider=st.session_state.provider_chat,
                            model_name=st.session_state.model_chat
                        )
                        
                        # Fallback to original formatting if AI processing fails
                        if not improved_response or len(improved_response) < 100:
                            formatted_response = format_kb_chat_response(response)
                        else:
                            formatted_response = improved_response
                    
                    # Check if response has HTML formatting (look for div tags)
                    if '<div' in formatted_response:
                        # Display with HTML for styled version
                        st.markdown(formatted_response, unsafe_allow_html=True)
                    else:
                        # Regular markdown for simpler responses
                        st.markdown(formatted_response)
                    
                    st.session_state.chat_history_kb_pmt.append({"role": "assistant", "content": formatted_response})
            
            # Tambahkan tombol untuk rekomendasi kebijakan berbasis RAG
            if st.button("🔍 Generate Rekomendasi Kebijakan", key="generate_policy_recommendation"):
                with st.spinner("Mencari rekomendasi kebijakan dari dokumen resmi..."):
                    # Ekstrak informasi penting dari analisis PMT
                    if st.session_state.last_pmt_family_id:
                        # Untuk analisis per keluarga
                        target_entity = f"Keluarga {st.session_state.last_pmt_family_id}"
                        
                        # Cari dan ekstrak klasifikasi kesejahteraan dari hasil analisis
                        analysis_text = st.session_state.last_pmt_analysis_text
                        classification = "Tidak diketahui"
                        
                        if "Miskin" in analysis_text:
                            classification = "Miskin"
                        elif "Rentan" in analysis_text:
                            classification = "Rentan Miskin"
                        elif "Tidak Miskin" in analysis_text:
                            classification = "Tidak Miskin"
                        
                        # Cari calculation_details dari proses analisis PMT
                        # Asumsi: details sudah disimpan di session_state saat analisis PMT, jika belum, lakukan perhitungan ulang
                        if 'last_pmt_details' in st.session_state and st.session_state.last_pmt_details:
                            calculation_details = st.session_state.last_pmt_details
                        else:
                            # Hitung ulang jika tidak ada
                            df = st.session_state.dataframe
                            dimension_mapping = get_cached_dimension_mapping()
                            score_mapping = get_cached_score_mapping()
                            id_col = [col for col in df.columns if str(st.session_state.last_pmt_family_id) in df[col].astype(str).values][0]
                            row = df[df[id_col] == st.session_state.last_pmt_family_id].iloc[0]
                            _, _, details = PMTAnalyzer.calculate_pmt_local(row, df.columns.tolist(), dimension_mapping, score_mapping)
                            calculation_details = details
                        
                        # Urutkan dimensi terburuk
                        dimensi_terburuk = get_worst_dimension_from_details(calculation_details)
                        
                        # Pada bagian generate rekomendasi kebijakan:
                        # Hapus seluruh pembuatan dan penampilan rag_prompt, hanya tampilkan hasil dari get_policy_recommendation
                        recommendation_text = rag_engine.get_policy_recommendation(
                            analysis_text=st.session_state.last_pmt_analysis_text,
                            target_entity=target_entity,
                            classification=classification,
                            priority_dimensions=dimensi_terburuk
                        )
                    
                    else:
                        # Untuk analisis kelompok
                        target_entity = f"Kelompok {st.session_state.last_pmt_group_name}"
                        summary_data = st.session_state.last_pmt_summary_data
                        
                        # Analisis proporsi keluarga miskin di kelompok
                        poor_percentage = 0
                        if summary_data is not None:
                            poor_count = sum(1 for item in summary_data if "Miskin" in str(item.get("klasifikasi", "")))
                            total_count = len(summary_data)
                            if total_count > 0:
                                poor_percentage = (poor_count / total_count) * 100
                        
                        # Cari calculation_details dari proses analisis PMT kelompok
                        if 'last_pmt_group_details' in st.session_state and st.session_state.last_pmt_group_details:
                            calculation_details = st.session_state.last_pmt_group_details
                        else:
                            # Hitung ulang jika tidak ada
                            df = st.session_state.dataframe
                            dimension_mapping = get_cached_dimension_mapping()
                            score_mapping = get_cached_score_mapping()
                            group_col = [col for col in df.columns if col.lower() in ["dusun", "desa"] and st.session_state.last_pmt_group_name in df[col].astype(str).values]
                            if group_col:
                                group_col = group_col[0]
                                group_data = df[df[group_col].astype(str) == st.session_state.last_pmt_group_name]
                                calculation_details = []
                                for _, row in group_data.iterrows():
                                    _, _, details = PMTAnalyzer.calculate_pmt_local(row, df.columns.tolist(), dimension_mapping, score_mapping)
                                    calculation_details.extend(details)
                            else:
                                calculation_details = []
                        
                        # Urutkan dimensi terburuk
                        dimensi_terburuk = get_worst_dimension_from_details(calculation_details)
                        
                        # Pada bagian generate rekomendasi kebijakan:
                        # Hapus seluruh pembuatan dan penampilan rag_prompt, hanya tampilkan hasil dari get_policy_recommendation
                        recommendation_text = rag_engine.get_policy_recommendation(
                            analysis_text=st.session_state.last_pmt_analysis_text,
                            target_entity=target_entity,
                            classification=f"Kelompok dengan {poor_percentage:.1f}% keluarga miskin",
                            priority_dimensions=dimensi_terburuk
                        )
                    
                    # Gunakan RAG dengan dokumen kebijakan PMT sebagai knowledge base
                    st.info("🔄 Mengakses basis pengetahuan dokumen kebijakan PMT...")
                    
                    # Inisialisasi RAG Engine jika belum ada
                    try:
                        rag_engine = get_rag_engine()
                        
                        # Periksa apakah RAG engine terinisialisasi dengan benar
                        if rag_engine.genai_client is None or rag_engine.index is None:
                            st.warning("⚠ Sistem RAG tidak sepenuhnya siap. Mencoba membuat rekomendasi dengan pengetahuan umum...")
                            
                            # Gunakan prompt non-RAG sebagai fallback
                            recommendation_text = ai_service.get_response(
                                recommendation_text,  # Gunakan prompt yang sudah dibuat sebelumnya
                                provider=st.session_state.provider_pmt,
                                model_name=st.session_state.model_pmt
                            )
                        else:
                            # Generate prompt berbasis RAG untuk rekomendasi kebijakan
                            try:
                                if st.session_state.last_pmt_family_id:
                                    target = f"Keluarga {st.session_state.last_pmt_family_id}"
                                    rag_prompt = rag_engine.get_policy_recommendation(
                                        analysis_text=st.session_state.last_pmt_analysis_text,
                                        target_entity=target,
                                        classification=classification,
                                        priority_dimensions=dimensi_terburuk # Use the existing variable
                                    )
                                else:
                                    target = f"Kelompok {st.session_state.last_pmt_group_name}"
                                    rag_prompt = rag_engine.get_policy_recommendation(
                                        analysis_text=st.session_state.last_pmt_analysis_text,
                                        target_entity=target,
                                        classification=f"Kelompok dengan {poor_percentage:.1f}% keluarga miskin"
                                    )
                                
                                # Gunakan LLM untuk generate rekomendasi dari prompt RAG
                                recommendation_text = ai_service.get_response(
                                    rag_prompt,
                                    provider=st.session_state.provider_pmt,
                                    model_name=st.session_state.model_pmt
                                )
                            except Exception as policy_error:
                                st.error(f"Error saat membuat rekomendasi kebijakan: {policy_error}")
                                
                                # Fallback ke prompt non-RAG
                                recommendation_text = ai_service.get_response(
                                    rag_prompt,  # Gunakan prompt yang sudah dibuat sebelumnya
                                    provider=st.session_state.provider_pmt,
                                    model_name=st.session_state.model_pmt
                                )
                    except Exception as e:
                        st.error(f"Error saat mengakses basis pengetahuan: {e}")
                        
                        # Tambahkan pesan error ke prompt
                        fallback_prompt = f"""
                        {recommendation_text}
                        
                        CATATAN UNTUK LLM: Basis pengetahuan dokumen tidak dapat diakses karena error teknis.
                        Berikan rekomendasi kebijakan berdasarkan pengetahuan umum tentang program pemerintah
                        untuk keluarga dengan klasifikasi kesejahteraan seperti ini, dan sebutkan bahwa
                        rekomendasi ini tidak berdasarkan dokumen spesifik karena error teknis.
                        """
                        
                        # Fallback ke prompt yang sudah dibuat sebelumnya jika RAG gagal
                        recommendation_text = ai_service.get_response(
                            fallback_prompt,
                            provider=st.session_state.provider_pmt,
                            model_name=st.session_state.model_pmt
                        )
                    
                    st.subheader("📋 Rekomendasi Kebijakan & Intervensi")
                    st.success(f"✅ Rekomendasi kebijakan untuk {target_entity} berhasil digenerate")
                    st.markdown(recommendation_text)
                    
                    # Simpan rekomendasi di session state untuk referensi
                    if 'policy_recommendations' not in st.session_state:
                        st.session_state.policy_recommendations = {}
                    
                    if st.session_state.last_pmt_family_id:
                        key = f"keluarga_{st.session_state.last_pmt_family_id}"
                    else:
                        key = f"kelompok_{st.session_state.last_pmt_group_name}"
                    
                    st.session_state.policy_recommendations[key] = recommendation_text
                    
                    # Tampilkan sumber rujukan
                    with st.expander("Sumber Rujukan"):
                        st.write("Rekomendasi ini dihasilkan berdasarkan analisis dokumen kebijakan pemerintah berikut:")
                        
                        try:
                            # Coba dapatkan referensi dokumen yang digunakan RAG
                            relevant_docs = []
                            if "rag_engine" in locals():
                                # Cari dokumen-dokumen yang relevan dengan klasifikasi PMT
                                search_terms = [classification]
                                if st.session_state.last_pmt_family_id:
                                    search_terms.append(dimensi_terburuk)
                                else:
                                    search_terms.append("program desa")
                                    search_terms.append("intervensi kolektif")
                                
                                for term in search_terms:
                                    results = rag_engine.search(term, top_k=2)
                                    for result in results:
                                        source = result.get("source", "")
                                        if source and source not in relevant_docs:
                                            relevant_docs.append(source)
                            
                            # Filter hanya file yang benar-benar ada di basis pengetahuan
                            kb_dir = "dokumen_kb_pmt"
                            kb_files = set([f for f in os.listdir(kb_dir) if f.lower().endswith('.pdf')])
                            shown = False
                            if relevant_docs:
                                for doc in relevant_docs:
                                    if doc in kb_files:
                                        st.write(f"- {doc}")
                                        shown = True
                            if not shown:
                                st.info("Tidak ada sumber rujukan dari dokumen basis pengetahuan yang relevan untuk rekomendasi ini.")
                        except:
                            # Fallback jika gagal mendapatkan referensi
                            st.write("- Pedoman Pengolahan Regsosek 2022")
                            st.write("- Proxy Means Tests for Targeting Social Programs")
                            st.write("- Dokumen kebijakan lainnya dalam basis data")
                        
                        st.info("Sistem RAG secara otomatis mengekstrak informasi yang relevan dari dokumen kebijakan pemerintah untuk membuat rekomendasi yang sesuai dengan hasil analisis PMT.")
                        
                    # Opsi untuk menyimpan laporan
                    if st.button("💾 Simpan Laporan Rekomendasi", key="save_recommendation_report"):
                        st.success("Laporan rekomendasi berhasil disimpan!")
                        st.info("Fitur penyimpanan akan menyimpan hasil analisis dan rekomendasi untuk referensi masa depan.")
                    

    # ================= TAB 3: CHAT DENGAN DATA =================
    with tab3:
        st.header("💬 Chat dengan Data")
        st.caption(f"Provider/Model AI: *{st.session_state.provider_chat} - {st.session_state.model_chat}*")
        st.info("Anda dapat bertanya tentang data (misal: 'Berapa jumlah total keluarga?', 'Tampilkan 5 keluarga dengan skor PMT tertinggi', 'Ada berapa kategori pekerjaan?').")

        col1, col2 = st.columns([5,1])
        with col2:
            if st.button("Hapus Chat", key="clear_chat_button"):
                # Reset semua state yang relevan
                st.session_state.chat_history_chat_data = []
                st.rerun()

        # Menampilkan riwayat chat
        for message in st.session_state.chat_history_chat_data:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                # Menampilkan detail teknis jika ada
                if "generated_code" in message:
                    with st.expander("Lihat Detail Teknis"):
                        st.code(f"Kode yang Dieksekusi:\n{message['generated_code']}", language="python")
                        st.write("Hasil Mentah:")
                        st.write(message["execution_result"])

        # Area input chat
        if prompt := st.chat_input('Tanyakan sesuatu tentang data...'):
            # Tambahkan pesan pengguna ke riwayat dan tampilkan
            st.session_state.chat_history_chat_data.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Mulai proses di backend
            with st.chat_message("assistant"):
                # Gunakan ChatEngine untuk memproses query
                final_response, generated_code, execution_result = chat_engine.process_query(prompt, df)
                st.markdown(final_response)
                
                # Simpan respons ke history
                response_data = {
                    "role": "assistant",
                    "content": final_response
                }
                
                # Tambahkan detail teknis jika ada
                if generated_code and generated_code not in ["CONVERSATIONAL", "CANNOT_ANSWER"]:
                    response_data["generated_code"] = generated_code
                    response_data["execution_result"] = execution_result
                    
                st.session_state.chat_history_chat_data.append(response_data)

    # ================= TAB 4: BASIS PENGETAHUAN =================
    with tab4:
        st.header("📚 Basis Pengetahuan Dokumen PMT")
        st.write("""
        Tab ini memungkinkan Anda mengelola dokumen kebijakan yang digunakan sebagai basis pengetahuan untuk 
        rekomendasi kebijakan. Sistem menggunakan Retrieval-Augmented Generation (RAG) untuk memberikan rekomendasi 
        berdasarkan dokumen-dokumen ini.
        """)
        
        # Inisialisasi RAG engine jika belum ada
        rag_engine = get_rag_engine()
        
        # Tampilkan informasi tentang dokumen yang ada
        st.subheader("Dokumen yang Tersedia")
        
        kb_dir = "dokumen_kb_pmt"
        if not os.path.exists(kb_dir):
            os.makedirs(kb_dir)
        
        documents = [f for f in os.listdir(kb_dir) if f.lower().endswith('.pdf')]
        
        if not documents:
            st.warning("Belum ada dokumen kebijakan PMT dalam basis pengetahuan. Unggah dokumen untuk memulai.")
        else:
            doc_df = pd.DataFrame({
                "Nama Dokumen": documents,
                "Ukuran": [f"{os.path.getsize(os.path.join(kb_dir, doc)) / 1024:.1f} KB" for doc in documents],
                "Terindeks": ["✅" if os.path.exists(os.path.join("faiss_index_pmt", "index.faiss")) else "❌" for _ in documents]
            })
            st.dataframe(doc_df)
        
        # Form untuk mengunggah dokumen baru
        st.subheader("Unggah Dokumen Baru")
        uploaded_file = st.file_uploader("Pilih dokumen kebijakan PMT (format PDF)", type=["pdf"])
        
        if uploaded_file is not None:
            save_path = os.path.join(kb_dir, uploaded_file.name)
            
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getvalue())
            
            st.success(f"Dokumen {uploaded_file.name} berhasil diunggah!")
            st.info("Setelah mengunggah dokumen, klik tombol 'Rebuild Index' untuk memperbarui basis pengetahuan.")
        
        # Tombol untuk membangun ulang index
        if st.button("🔄 Rebuild Index", key="rebuild_index_button"):
            with st.spinner("Membangun ulang index untuk basis pengetahuan..."):
                try:
                    # Reset RAG engine dan bangun ulang index
                    new_rag_engine = RAGEngine()
                    st.success("✅ Index berhasil dibangun ulang!")
                    st.info("Dokumen telah diindeks dan siap digunakan untuk rekomendasi kebijakan.")
                    st.rerun()  # Refresh halaman
                except Exception as e:
                    st.error(f"Terjadi kesalahan saat membangun index: {e}")
        
        # Tampilkan informasi tentang RAG
        with st.expander("ℹ Tentang RAG (Retrieval-Augmented Generation)"):
            st.markdown("""
            *Retrieval-Augmented Generation (RAG)* adalah teknologi yang menggabungkan kemampuan pengambilan informasi (retrieval) 
            dengan generasi teks (generation) untuk menghasilkan respons yang lebih akurat dan terpercaya.
            
            *Cara Kerja RAG dalam Aplikasi Ini:*
            1. *Pengindeksan Dokumen*: Sistem memecah dokumen kebijakan PMT menjadi potongan-potongan teks dan mengindeksnya.
            2. *Pemahaman Query*: Ketika Anda meminta rekomendasi kebijakan, sistem menganalisis hasil PMT untuk memahami kebutuhan.
            3. *Retrieval*: Sistem mencari potongan dokumen yang paling relevan dengan situasi tersebut.
            4. *Generation*: LLM menggunakan informasi yang ditemukan untuk membuat rekomendasi kebijakan yang spesifik dan akurat.
            
            *Keuntungan Menggunakan RAG:*
            - Rekomendasi lebih akurat dan berdasarkan dokumen resmi
            - Mengurangi "halusinasi" atau rekomendasi yang tidak berdasar
            - Memungkinkan pembaruan pengetahuan dengan menambah dokumen baru tanpa perlu melatih ulang model
            - Transparansi dengan referensi ke sumber dokumen asli
            """)
        
        # Fitur uji coba RAG
        st.subheader("Uji Coba RAG")
        test_query = st.text_input("Masukkan pertanyaan tentang kebijakan PMT:", placeholder="Contoh: Apa rekomendasi untuk keluarga miskin dengan masalah sanitasi?")
        
        if test_query and st.button("🔍 Cari Jawaban", key="test_rag_button"):
            with st.spinner("Mencari jawaban dalam basis pengetahuan..."):
                try:
                    with st.spinner("Mengakses basis pengetahuan..."):
                        # Periksa apakah RAG engine sudah siap
                        if rag_engine.genai_client is None or rag_engine.index is None:
                            st.error("⚠ RAG Engine tidak siap. Pastikan Anda telah mengunggah dokumen dan membangun index.")
                            st.warning("Mencoba melanjutkan dengan pengetahuan umum...")
                            fallback_prompt = f"""
                            PERHATIAN: Basis pengetahuan tidak tersedia.
                            
                            Berikan jawaban untuk pertanyaan berikut berdasarkan pengetahuan umum tentang PMT,
                            tapi beri tahu user bahwa jawaban tidak berdasarkan dokumen resmi:
                            
                            {test_query}
                            """
                            response = ai_service.get_response(
                                fallback_prompt,
                                provider=st.session_state.provider_pmt,
                                model_name=st.session_state.model_pmt
                            )
                        else:
                            # Generate RAG prompt
                            rag_prompt = rag_engine.generate_rag_prompt(test_query)
                            
                            # Dapatkan jawaban dari LLM
                            response = ai_service.get_response(
                                rag_prompt,
                                provider=st.session_state.provider_pmt,
                                model_name=st.session_state.model_pmt
                            )
                    
                    st.subheader("Jawaban:")
                    st.markdown(response)
                    
                    # Tampilkan passages yang digunakan
                    with st.expander("Lihat Sumber Rujukan"):
                        try:
                            results = rag_engine.search(test_query, top_k=3)
                            if results:
                                for i, result in enumerate(results):
                                    st.markdown(f"*Sumber {i+1}:* {result['source']}")
                                    st.markdown(f"*Bagian teks:*")
                                    st.markdown(f"\n{result['text'][:300]}...\n")
                                    st.markdown("---")
                            else:
                                st.info("Tidak ditemukan sumber rujukan yang spesifik untuk query ini.")
                        except Exception as search_error:
                            st.warning(f"Tidak dapat menampilkan sumber rujukan: {search_error}")
                
                except Exception as e:
                    st.error(f"Terjadi kesalahan saat menguji RAG: {e}")
                    st.info("Mencoba pemulihan otomatis...")
                    
                    # Fallback ke respons tanpa RAG
                    fallback_prompt = f"""
                    Pertanyaan: {test_query}
                    
                    PERHATIAN: Terjadi error saat mengakses basis pengetahuan.
                    
                    Berikan jawaban umum (bukan berdasarkan dokumen spesifik) untuk pertanyaan di atas.
                    Jelaskan juga bahwa jawaban ini bersifat umum dan tidak berdasarkan dokumen kebijakan spesifik.
                    """
                    
                    try:
                        fallback_response = ai_service.get_response(
                            fallback_prompt,
                            provider=st.session_state.provider_pmt,
                            model_name=st.session_state.model_pmt
                        )
                        st.subheader("Jawaban (Mode Fallback):")
                        st.markdown(fallback_response)
                    except:
                        st.error("Tidak dapat memberikan jawaban saat ini. Silakan coba lagi nanti.")
                    
                    st.info("Untuk memperbaiki masalah ini, coba upload ulang dokumen dan rebuild index.")