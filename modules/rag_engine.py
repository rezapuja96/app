import os
import re
import faiss
import numpy as np
import pandas as pd
import pickle
from typing import List, Dict, Any, Tuple
import PyPDF2
import streamlit as st
from google import genai

class RAGEngine:
    """
    Kelas untuk implementasi Retrieval-Augmented Generation menggunakan dokumen kebijakan PMT
    """
    
    def _safe_st_call(self, method_name, *args, **kwargs):
        """
        Helper method untuk memanggil fungsi Streamlit dengan aman
        
        Args:
            method_name: Nama method streamlit yang dipanggil ('info', 'error', dsb)
            *args, **kwargs: Argumen yang diteruskan ke method streamlit
            
        Returns:
            None
        """
        try:
            if st is not None and hasattr(st, method_name):
                method = getattr(st, method_name)
                return method(*args, **kwargs)
            else:
                # Fallback ke print jika streamlit tidak tersedia
                print(f"[{method_name.upper()}]", *args)
                return None
        except Exception as e:
            print(f"Error calling streamlit.{method_name}: {str(e)}")
            print(*args)
            return None
    
    def __init__(self, model_name="gemini-embedding-001", kb_dir="dokumen_kb_pmt", index_dir="faiss_index_pmt", 
                 chunk_size=1000, overlap=200, index_type="flat_l2"):
        """
        Inisialisasi RAG Engine
        Args:
            model_name: Model Gemini embedding yang digunakan
            kb_dir: Direktori berisi dokumen basis pengetahuan PMT
            index_dir: Direktori untuk menyimpan index FAISS
            chunk_size: Ukuran chunk teks default (dapat dioverride)
            overlap: Jumlah overlap antar chunks default (dapat dioverride)
            index_type: Tipe FAISS index ("flat_l2", "hnsw" dll)
        """
        self.model_name = model_name
        self.kb_dir = kb_dir
        self.index_dir = index_dir
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.index_type = index_type
        self.genai_client = None
        self.index = None
        self.passages = []
        self.index_path = os.path.join(self.index_dir, "index.faiss")
        self.passages_path = os.path.join(self.index_dir, "index.pkl")
        self.metadata_path = os.path.join(self.index_dir, "metadata.pkl")
        self.index_quality = 0.0  # Kualitas index dari 0-1
        self._initialize()

    def _initialize(self):
        try:
            # Load Gemini embedding model
            st.info("Loading Gemini embedding model...")
            try:
                self.genai_client = genai.Client()
                st.success("Gemini embedding model berhasil dimuat")
            except Exception as model_error:
                st.error(f"Error saat memuat Gemini embedding: {model_error}")
                st.error("RAG Engine tidak dapat diinisialisasi sepenuhnya. Beberapa fungsi mungkin tidak berfungsi.")
                return
                
            # Cek apakah perlu rebuild index berdasarkan perubahan dokumen
            docs_changed = self._check_kb_changes()
            
            # Cek apakah index sudah ada
            if os.path.exists(self.index_path) and os.path.exists(self.passages_path) and not docs_changed:
                try:
                    self._load_index()
                    # Evaluasi kualitas index setelah loading
                    if os.path.exists(self.metadata_path):
                        try:
                            with open(self.metadata_path, 'rb') as f:
                                metadata = pickle.load(f)
                                self.index_quality = metadata.get('quality', 0.0)
                            st.success(f"Index berhasil dimuat (Kualitas: {self.index_quality:.2f}) dan siap digunakan")
                        except:
                            st.warning("Metadata index tidak dapat dibaca, menggunakan nilai default")
                            
                    # Cek apakah kualitas index cukup baik, jika tidak, rebuild
                    if self.index_quality < 0.7:  # Threshold kualitas
                        st.warning(f"Kualitas index ({self.index_quality:.2f}) di bawah ambang batas. Mencoba rebuild index...")
                        self._build_index()
                except Exception as load_error:
                    st.error(f"Error saat memuat index: {load_error}")
                    st.warning("Index mungkin rusak. Melakukan rebuild index otomatis...")
                    self._build_index()
            else:
                # Jika docs_changed adalah True, berarti ada perubahan pada dokumen
                if docs_changed:
                    st.info("Terdeteksi perubahan pada dokumen basis pengetahuan. Melakukan rebuild index...")
                
                kb_dir_exists = os.path.exists(self.kb_dir)
                if not kb_dir_exists:
                    try:
                        os.makedirs(self.kb_dir, exist_ok=True)
                        st.info(f"Direktori basis pengetahuan '{self.kb_dir}' dibuat")
                    except Exception as mkdir_error:
                        st.error(f"Gagal membuat direktori basis pengetahuan: {mkdir_error}")
                if kb_dir_exists and os.path.isdir(self.kb_dir):
                    pdf_files = [f for f in os.listdir(self.kb_dir) if f.lower().endswith('.pdf')]
                    if pdf_files:
                        try:
                            self._build_index()
                        except Exception as build_error:
                            st.error(f"Error saat membangun index: {build_error}")
                    else:
                        st.warning(f"Tidak ada dokumen PDF di direktori '{self.kb_dir}'. Silakan unggah dokumen terlebih dahulu.")
                else:
                    st.error(f"Direktori basis pengetahuan '{self.kb_dir}' tidak ada atau bukan direktori")
        except Exception as e:
            st.error(f"Error saat menginisialisasi RAG Engine: {e}")
            st.warning("Sistem RAG mungkin tidak berfungsi dengan baik. Silakan periksa kembali konfigurasi dan ketersediaan dokumen.")
    
    def _check_kb_changes(self):
        """
        Memeriksa apakah ada perubahan pada dokumen basis pengetahuan
        Returns:
            boolean: True jika ada perubahan, False jika tidak
        """
        try:
            # Cek apakah direktori KB ada
            if not os.path.exists(self.kb_dir) or not os.path.isdir(self.kb_dir):
                st.warning(f"Direktori basis pengetahuan '{self.kb_dir}' tidak ada atau bukan direktori.")
                return True  # Anggap ada perubahan untuk memaksa pembuatan index baru
                
            # Cek metadata
            if os.path.exists(self.metadata_path):
                try:
                    with open(self.metadata_path, 'rb') as f:
                        metadata = pickle.load(f)
                        
                    # Pastikan metadata valid
                    if not isinstance(metadata, dict):
                        st.warning("Metadata tidak valid (bukan dictionary), akan rebuild index.")
                        return True
                        
                    last_modified_dates = metadata.get('last_modified_dates', {})
                    
                    # Pastikan last_modified_dates valid
                    if not isinstance(last_modified_dates, dict):
                        st.warning("Metadata tanggal modifikasi tidak valid, akan rebuild index.")
                        return True
                except Exception as load_error:
                    st.warning(f"Error saat memuat metadata: {str(load_error)}")
                    return True
                    
                # Bandingkan dengan tanggal modifikasi saat ini
                current_files = {}
                pdf_files = [f for f in os.listdir(self.kb_dir) if f.lower().endswith('.pdf')]
                
                if not pdf_files:
                    st.warning("Tidak ada file PDF di direktori basis pengetahuan.")
                    if last_modified_dates:
                        st.info("Semua dokumen telah dihapus, perlu rebuild index.")
                        return True
                    return False  # Tidak ada file dan tidak ada metadata - tidak perlu rebuild
                
                for filename in pdf_files:
                    try:
                        file_path = os.path.join(self.kb_dir, filename)
                        current_files[filename] = os.path.getmtime(file_path)
                    except Exception as file_error:
                        st.warning(f"Error saat mengakses file {filename}: {str(file_error)}")
                        return True  # Anggap ada perubahan jika ada error pada file
                
                # Cek jika jumlah file berbeda
                if len(current_files) != len(last_modified_dates):
                    st.info(f"Jumlah dokumen berubah: sebelumnya {len(last_modified_dates)}, sekarang {len(current_files)}.")
                    return True
                
                # Cek jika ada file baru atau diubah
                changes_detected = False
                for filename, mtime in current_files.items():
                    if filename not in last_modified_dates:
                        st.info(f"Dokumen baru terdeteksi: {filename}")
                        changes_detected = True
                    elif abs(mtime - last_modified_dates[filename]) > 0.001:  # Toleransi kecil untuk perbedaan floating point
                        st.info(f"Dokumen diubah terdeteksi: {filename}")
                        changes_detected = True
                
                # Cek jika ada file yang dihapus
                for filename in last_modified_dates:
                    if filename not in current_files:
                        st.info(f"Dokumen dihapus terdeteksi: {filename}")
                        changes_detected = True
                        
                return changes_detected
            else:
                # Metadata belum ada
                st.info("File metadata tidak ditemukan, akan membuat index baru.")
                return True
        except Exception as e:
            st.error(f"Error saat memeriksa perubahan dokumen: {str(e)}")
            import traceback
            st.error(f"Detail error: {traceback.format_exc()}")
            return True  # Jika error, anggap ada perubahan untuk aman

    def _load_index(self):
        """Load FAISS index dari disk"""
        try:
            st.info("Loading FAISS index...")
            self.index = faiss.read_index(self.index_path)
            
            with open(self.passages_path, 'rb') as f:
                self.passages = pickle.load(f)
            
            # Load metadata jika ada
            if os.path.exists(self.metadata_path):
                with open(self.metadata_path, 'rb') as f:
                    metadata = pickle.load(f)
                    self.index_quality = metadata.get('quality', 0.0)
                    self.chunk_size = metadata.get('chunk_size', self.chunk_size)
                    self.overlap = metadata.get('overlap', self.overlap)
                    index_type = metadata.get('index_type', 'flat_l2')
                    st.info(f"Index metadata: quality={self.index_quality:.2f}, chunk_size={self.chunk_size}, overlap={self.overlap}, type={index_type}")
                
            # Evaluasi kualitas index dengan test queries jika kualitas belum diketahui
            if self.index_quality <= 0:
                st.info("Mengevaluasi kualitas index...")
                self.index_quality = self._evaluate_index_quality()
                self._save_metadata()
                
            st.success(f"Index berhasil dimuat: {len(self.passages)} passages tersedia (Kualitas: {self.index_quality:.2f})")
        except Exception as e:
            st.error(f"Error saat memuat index: {e}")
            # Jika gagal memuat, build ulang index
            self._build_index()
            
    def _save_metadata(self):
        """Simpan metadata index ke disk"""
        try:
            # Kumpulkan tanggal modifikasi dokumen
            last_modified_dates = {}
            if os.path.exists(self.kb_dir):
                for filename in os.listdir(self.kb_dir):
                    if filename.lower().endswith('.pdf'):
                        try:
                            file_path = os.path.join(self.kb_dir, filename)
                            last_modified_dates[filename] = os.path.getmtime(file_path)
                        except Exception as file_error:
                            st.warning(f"Tidak dapat mengakses file {filename}: {str(file_error)}")
            
            # Format timestamp sebagai string untuk menghindari masalah serialisasi
            timestamp_str = str(pd.Timestamp.now())
            
            # Buat metadata dengan penanganan error
            try:
                metadata = {
                    'quality': float(self.index_quality) if hasattr(self, 'index_quality') else 0.0,
                    'chunk_size': int(self.chunk_size) if hasattr(self, 'chunk_size') else 1000,
                    'overlap': int(self.overlap) if hasattr(self, 'overlap') else 200,
                    'index_type': str(self.index_type) if hasattr(self, 'index_type') else "flat_l2",
                    'last_modified_dates': last_modified_dates,
                    'passages_count': len(self.passages) if hasattr(self, 'passages') and self.passages else 0,
                    'created_at': timestamp_str,
                }
            except Exception as meta_error:
                st.warning(f"Error saat membuat metadata: {str(meta_error)}")
                # Metadata minimal
                metadata = {
                    'quality': 0.0,
                    'created_at': timestamp_str,
                }
            
            # Pastikan direktori untuk metadata ada
            os.makedirs(os.path.dirname(self.metadata_path), exist_ok=True)
            
            # Simpan metadata
            try:
                with open(self.metadata_path, 'wb') as f:
                    pickle.dump(metadata, f)
                st.info(f"Metadata berhasil disimpan ke {self.metadata_path}")
            except Exception as save_error:
                st.warning(f"Error saat menyimpan file metadata: {str(save_error)}")
                
        except Exception as e:
            st.warning(f"Error saat menyimpan metadata: {str(e)}")

    def _extract_text_from_pdf(self, pdf_path):
        """Ekstrak teks dari file PDF"""
        text = ""
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                for page_num in range(len(reader.pages)):
                    text += reader.pages[page_num].extract_text() + "\n"
            return text
        except Exception as e:
            st.error(f"Error saat membaca PDF {pdf_path}: {e}")
            return ""
    
    def _chunk_text(self, text, chunk_size=None, overlap=None, adaptive=True):
        """
        Membagi teks menjadi chunks dengan overlap secara adaptif
        
        Args:
            text: Teks yang akan di-chunk
            chunk_size: Panjang karakter per chunk (jika None, gunakan self.chunk_size)
            overlap: Jumlah karakter overlap antar chunk (jika None, gunakan self.overlap)
            adaptive: Jika True, adaptasi ukuran chunk berdasarkan konten dokumen
            
        Returns:
            List of text chunks
        """
        # Gunakan default dari instance jika tidak diberikan
        if chunk_size is None:
            chunk_size = self.chunk_size
        if overlap is None:
            overlap = self.overlap
            
        # Analisis teks untuk menentukan adaptasi ukuran chunk jika perlu
        if adaptive:
            # Deteksi jenis konten dan sesuaikan ukuran chunk
            if len(text) < 5000:
                # Teks sangat pendek, gunakan ukuran chunk lebih kecil
                chunk_size = min(chunk_size, len(text) // 2)
                overlap = min(overlap, chunk_size // 4)
            elif re.search(r'(tabel|table|kolom|column|baris|row)', text.lower()):
                # Teks berisi tabel, gunakan overlap lebih besar agar tidak memotong tabel
                overlap = min(chunk_size // 2, overlap * 2)
            elif re.search(r'(pasal|ayat|undang|peraturan|keputusan|section|article)', text.lower()):
                # Teks peraturan/kebijakan, coba potong per pasal
                # Buat ukuran chunk lebih besar untuk mencakup pasal lengkap
                chunk_size = max(chunk_size, 2000)
            
            # Log adaptasi yang dilakukan
            st.info(f"Adaptasi chunking: chunk_size={chunk_size}, overlap={overlap}")
        
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = min(start + chunk_size, text_len)
            # Pastikan chunk tidak terpotong di tengah kalimat atau paragraf
            if end < text_len:
                # Prioritas untuk pemisahan:
                # 1. Paragraf baru
                # 2. Akhir kalimat (titik, tanda seru, tanda tanya)
                # 3. Akhir klausa (koma, titik koma, titik dua)
                
                # Cari garis baru terlebih dahulu (pemisahan paragraf)
                newline_pos = text.rfind('\n\n', end - min(overlap*2, end - start), end)
                if newline_pos > 0 and newline_pos > end - overlap*2:
                    end = newline_pos + 2  # +2 untuk memasukkan \n\n
                else:
                    # Cari akhir kalimat
                    for i in range(min(overlap, end - start)):
                        if text[end - i - 1] in ['.', '!', '?'] and text[end - i:end].strip():
                            end = end - i
                            break
                    
                    # Jika tidak menemukan akhir kalimat, cari koma atau pemisah lainnya
                    if end == min(start + chunk_size, text_len):
                        for i in range(min(overlap//2, end - start)):
                            if text[end - i - 1] in [',', ';', ':'] and text[end - i:end].strip():
                                end = end - i
                                break
            
            # Tambahkan chunk ke hasil
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(chunk_text)
            
            # Update posisi start dengan mempertimbangkan overlap
            start = end - overlap if end - overlap > start else end
        
        return chunks

    def _encode_text(self, texts):
        """
        Encode teks menggunakan Gemini embedding (Google GenAI)
        Args:
            texts: string atau list of string
        Returns:
            np.ndarray (batch_size, embedding_dim) jika list, (embedding_dim,) jika string
        """
        if isinstance(texts, str):
            contents = [texts]
        else:
            contents = list(texts)
        try:
            result = self.genai_client.models.embed_content(
                model=self.model_name,
                contents=contents
            )
            # result.embeddings adalah list
            embeddings = [np.array(e.values) for e in result.embeddings]
            if isinstance(texts, str):
                return embeddings[0]
            return np.stack(embeddings)
        except Exception as e:
            st.error(f"Error saat menggunakan Gemini embedding: {e}")
            raise e

    def _evaluate_index_quality(self, test_queries=None):
        """
        Evaluasi kualitas index menggunakan test queries
        
        Args:
            test_queries: List of test queries (Jika None, gunakan default)
            
        Returns:
            float: Skor kualitas index (0-1)
        """
        # Default test queries jika tidak ada yang diberikan
        if test_queries is None:
            test_queries = [
                "kebijakan pmt", 
                "program bantuan sosial", 
                "dimensi kemiskinan",
                "kriteria penerima bantuan",
                "dinas penanggung jawab"
            ]
        
        if not self.index or not self.passages:
            return 0.0
            
        try:
            # Hitung rata-rata skor hasil pencarian
            total_score = 0
            valid_results_count = 0
            
            for query in test_queries:
                # Gunakan _direct_search bukan search untuk menghindari rekursi
                results = self._direct_search(query, top_k=3)
                if results:
                    # Ambil skor rata-rata hasil
                    avg_score = sum(r['score'] for r in results) / len(results)
                    # Konversi ke skor kualitas (skor L2 distance lebih kecil = lebih baik)
                    # Kualitas = 1 / (1 + avg_distance)
                    quality_score = 1.0 / (1.0 + avg_score)
                    total_score += quality_score
                    valid_results_count += 1
            
            # Jika tidak ada hasil valid, anggap kualitas rendah
            if valid_results_count == 0:
                return 0.3  # Nilai default yang rendah
                
            # Skor akhir adalah rata-rata dari semua query
            final_score = total_score / valid_results_count
            st.info(f"Hasil evaluasi index: {final_score:.2f} dari {valid_results_count} test queries")
            
            return final_score
            
        except Exception as e:
            st.error(f"Error saat mengevaluasi index: {e}")
            return 0.0
    
    def _build_index(self, force_rebuild=False):
        """
        Build FAISS index dari dokumen di kb_dir
        
        Args:
            force_rebuild: Jika True, paksa rebuild meskipun index sudah ada
        """
        try:
            st.info("Building FAISS index from documents...")
            os.makedirs(self.index_dir, exist_ok=True)
            
            # Log proses untuk diagnostik
            start_time = pd.Timestamp.now()
            documents_processed = 0
            chunks_created = 0
            errors_list = []
            
            documents = []
            for filename in os.listdir(self.kb_dir):
                if filename.lower().endswith('.pdf'):
                    file_path = os.path.join(self.kb_dir, filename)
                    st.write(f"Processing: {filename}")
                    
                    try:
                        text = self._extract_text_from_pdf(file_path)
                        
                        # Deteksi tipe dokumen untuk chunking adaptif
                        is_tabular = re.search(r'(tabel|table|kolom|column|baris|row)', text.lower()) is not None
                        is_legal = re.search(r'(pasal|ayat|undang|peraturan|keputusan)', text.lower()) is not None
                        
                        # Adaptasi parameter chunking berdasarkan jenis dokumen
                        adaptive_chunk_size = self.chunk_size
                        adaptive_overlap = self.overlap
                        
                        if is_tabular:
                            adaptive_chunk_size = min(self.chunk_size * 2, 2000)  # Lebih besar untuk tabel
                            adaptive_overlap = min(adaptive_chunk_size // 2, 400)  # Overlap lebih besar
                            st.info(f"Dokumen tabular terdeteksi, menggunakan chunk_size={adaptive_chunk_size}, overlap={adaptive_overlap}")
                        elif is_legal:
                            adaptive_chunk_size = max(self.chunk_size, 1500)  # Lebih besar untuk dokumen hukum
                            adaptive_overlap = min(adaptive_chunk_size // 4, 300)
                            st.info(f"Dokumen hukum terdeteksi, menggunakan chunk_size={adaptive_chunk_size}, overlap={adaptive_overlap}")
                        
                        chunks = self._chunk_text(text, chunk_size=adaptive_chunk_size, 
                                                 overlap=adaptive_overlap, adaptive=True)
                        
                        for i, chunk in enumerate(chunks):
                            documents.append({
                                "text": chunk,
                                "source": filename,
                                "chunk_id": i,
                                "char_length": len(chunk),
                                "is_tabular": is_tabular,
                                "is_legal": is_legal
                            })
                        
                        documents_processed += 1
                        chunks_created += len(chunks)
                        
                    except Exception as doc_error:
                        error_msg = f"Error saat memproses {filename}: {str(doc_error)}"
                        st.error(error_msg)
                        errors_list.append(error_msg)
            
            self.passages = documents
            
            if not documents:
                st.error("Tidak ada dokumen yang diproses.")
                return
                
            st.info(f"Total {len(documents)} passages berhasil dibuat dari {documents_processed} dokumen")
            
            # Batch encode all passages (max 100 per batch)
            all_texts = [doc["text"] for doc in documents]
            all_embeddings = []
            batch_size = 100
            
            try:
                # Gunakan helper method untuk progress bar
                progress_bar = self._safe_st_call('progress', 0)
                
                for i in range(0, len(all_texts), batch_size):
                    batch_texts = all_texts[i:i+batch_size]
                    batch_embeddings = self._encode_text(batch_texts)
                    all_embeddings.append(batch_embeddings)
                    
                    # Update progress bar jika tersedia
                    if progress_bar is not None:
                        progress = min(1.0, (i + batch_size) / len(all_texts))
                        progress_bar.progress(progress, text=f"Encoding passages {i+1}-{min(i+batch_size, len(all_texts))} dari {len(all_texts)}")
                    else:
                        # Print progress jika tidak ada streamlit
                        if i % (batch_size * 2) == 0:  # Kurangi output dengan print setiap beberapa batch
                            print(f"Progress: {i+len(batch_texts)}/{len(all_texts)} passages ({int(i*100/len(all_texts))}%)")
                            
            except Exception as e:
                self._safe_st_call('error', f"Error saat encoding teks: {str(e)}")
                # Fallback: coba encode satu per satu untuk menemukan teks yang bermasalah
                self._safe_st_call('warning', "Mencoba encoding ulang satu per satu...")
                
                all_embeddings = []
                for i, text in enumerate(all_texts):
                    try:
                        embedding = self._encode_text(text)
                        all_embeddings.append(embedding.reshape(1, -1))
                    except Exception as embed_error:
                        self._safe_st_call('error', f"Gagal encoding chunk {i}: {str(embed_error)}")
                        # Hapus passage yang bermasalah
                        self.passages[i] = None
                
                # Filter passage yang None
                self.passages = [p for p in self.passages if p is not None]
                
                if not all_embeddings:
                    st.error("Gagal encoding semua passages. Index tidak dapat dibuat.")
                    return
            
            try:
                embeddings = np.vstack(all_embeddings)
                embeddings_np = np.array(embeddings).astype('float32')
            except Exception as vstack_error:
                st.error(f"Error saat menggabungkan embeddings: {str(vstack_error)}")
                return
                
            # Buat index FAISS sesuai tipe yang dipilih
            dimension = embeddings_np.shape[1]
            try:
                if self.index_type.lower() == "flat_l2":
                    self.index = faiss.IndexFlatL2(dimension)
                elif self.index_type.lower() == "hnsw":
                    # HNSW index lebih cepat untuk pencarian tetapi lebih lambat untuk build
                    self.index = faiss.IndexHNSWFlat(dimension, 32)  # 32 adalah M parameter untuk HNSW
                else:
                    # Default ke flat L2 jika tipe tidak dikenal
                    self.index = faiss.IndexFlatL2(dimension)
            except Exception as index_error:
                st.error(f"Error saat membuat FAISS index: {str(index_error)}")
                # Fallback ke IndexFlatL2
                self.index = faiss.IndexFlatL2(dimension)
            
            # Tambahkan embeddings ke index
            try:
                self.index.add(embeddings_np)
            except Exception as add_error:
                st.error(f"Error saat menambahkan embedding ke index: {str(add_error)}")
                return
                
            # Simpan index dan passages ke disk
            try:
                faiss.write_index(self.index, self.index_path)
                with open(self.passages_path, 'wb') as f:
                    pickle.dump(self.passages, f)
            except Exception as save_error:
                st.error(f"Error saat menyimpan index ke disk: {str(save_error)}")
                
            # Evaluasi kualitas index
            st.info("Evaluasi kualitas index...")
            try:
                self.index_quality = self._evaluate_index_quality()
            except Exception as eval_error:
                st.error(f"Error saat evaluasi index: {str(eval_error)}")
                self.index_quality = 0.5  # Nilai default
            
            # Simpan metadata
            try:
                self._save_metadata()
            except Exception as meta_error:
                st.error(f"Error saat menyimpan metadata: {str(meta_error)}")
            
            st.success(f"Index berhasil dibuat: {len(self.passages)} passages tersedia (Kualitas: {self.index_quality:.2f})")
            
            # Jika kualitas sangat rendah, berikan peringatan
            if self.index_quality < 0.5:
                st.warning(f"Kualitas index rendah ({self.index_quality:.2f}). Pertimbangkan untuk mengubah parameter chunking atau tipe index.")
            
            # Log durasi proses
            end_time = pd.Timestamp.now()
            duration_seconds = (end_time - start_time).total_seconds()
            st.info(f"Waktu pembuatan index: {duration_seconds:.1f} detik")
            
        except Exception as e:
            st.error(f"Error saat membuat index: {e}")
            import traceback
            st.error(f"Traceback: {traceback.format_exc()}")

    def get_index_status(self):
        """
        Dapatkan informasi status dan diagnostik tentang index saat ini
        
        Returns:
            dict: Informasi status index
        """
        status = {
            "index_exists": self.index is not None,
            "passages_count": len(self.passages) if self.passages else 0,
            "index_quality": self.index_quality,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "index_type": self.index_type,
            "files_indexed": [],
            "avg_chunk_length": 0,
            "last_build_time": None
        }
        
        # Dapatkan informasi file yang diindeks
        if self.passages:
            sources = {}
            total_length = 0
            
            for p in self.passages:
                source = p.get("source", "unknown")
                if source in sources:
                    sources[source] += 1
                else:
                    sources[source] = 1
                    
                # Hitung rata-rata panjang chunk
                if "text" in p:
                    total_length += len(p["text"])
            
            # Tambahkan informasi file
            for source, count in sources.items():
                status["files_indexed"].append({
                    "filename": source,
                    "chunks_count": count
                })
            
            # Hitung rata-rata panjang chunk
            if len(self.passages) > 0:
                status["avg_chunk_length"] = total_length / len(self.passages)
        
        # Dapatkan waktu build terakhir dari metadata
        if os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, 'rb') as f:
                    metadata = pickle.load(f)
                    if "created_at" in metadata:
                        status["last_build_time"] = metadata["created_at"]
            except:
                pass
                
        return status

    def _direct_search(self, query: str, top_k: int = 5) -> list:
        """
        Metode pencarian dasar tanpa fallback atau logging untuk menghindari rekursi
        Digunakan oleh _evaluate_index_quality
        
        Args:
            query: Query pencarian
            top_k: Jumlah hasil teratas yang dikembalikan
            
        Returns:
            List hasil pencarian berisi passages dan skornya
        """
        if not self.index or not self.passages or self.genai_client is None:
            return []
        
        try:
            # Encode dan transformasi query tanpa fallback
            query_vector = self._encode_text(query).reshape(1, -1).astype('float32')
            
            # Lakukan pencarian
            scores, indices = self.index.search(query_vector, top_k)
            
            # Proses hasil tanpa logging atau transformasi tambahan
            results = []
            for i, idx in enumerate(indices[0]):
                if idx < len(self.passages) and idx >= 0:
                    result = {
                        "text": self.passages[idx]["text"],
                        "source": self.passages[idx]["source"],
                        "chunk_id": self.passages[idx]["chunk_id"],
                        "score": float(scores[0][i])
                    }
                    results.append(result)
                    
            return results
        except:
            return []

    def search(self, query: str, top_k: int = 5) -> list:
        """
        Cari passages yang relevan dengan query
        Args:
            query: Query pencarian
            top_k: Jumlah hasil teratas yang dikembalikan
        Returns:
            List hasil pencarian berisi passages dan skornya
        """
        if self.genai_client is None:
            st.warning("Gemini client belum diinisialisasi, mencoba inisialisasi ulang...")
            try:
                self.genai_client = genai.Client()
            except Exception as e:
                st.error(f"Gagal menginisialisasi Gemini client: {e}")
                return []
        if self.index is None:
            st.warning("FAISS index belum diinisialisasi, mencoba memuat index...")
            if os.path.exists(self.index_path):
                try:
                    self._load_index()
                except Exception as e:
                    st.error(f"Gagal memuat index: {e}")
                    return []
            else:
                st.error("Index belum dibuat. Silakan unggah dokumen dan build index terlebih dahulu.")
                return []
        if not self.passages:
            st.warning("Tidak ada passages tersedia dalam index")
            return []
        try:
            # Ambil waktu mulai untuk logging performa
            start_time = pd.Timestamp.now()
            
            # Encode dan transformasi query
            query_vector = self._encode_text(query).reshape(1, -1).astype('float32')
            
            # Lakukan pencarian
            scores, indices = self.index.search(query_vector, top_k)
            
            # Hitung waktu pencarian
            search_time = (pd.Timestamp.now() - start_time).total_seconds()
            
            # Proses hasil
            results = []
            for i, idx in enumerate(indices[0]):
                if idx < len(self.passages) and idx >= 0:
                    # Perkaya hasil dengan metadata tambahan
                    result = {
                        "text": self.passages[idx]["text"],
                        "source": self.passages[idx]["source"],
                        "chunk_id": self.passages[idx]["chunk_id"],
                        "score": float(scores[0][i])
                    }
                    
                    # Tambahkan metadata lain jika ada
                    for key in ["char_length", "is_tabular", "is_legal"]:
                        if key in self.passages[idx]:
                            result[key] = self.passages[idx][key]
                    
                    results.append(result)
            
            # Log kinerja pencarian
            if results:
                st.info(f"Pencarian selesai dalam {search_time:.3f} detik, menemukan {len(results)} hasil")
            else:
                st.info(f"Tidak ditemukan hasil yang relevan untuk query: '{query}' (waktu pencarian: {search_time:.3f} detik)")
                
                # Coba lakukan pencarian dengan transformasi query
                if ' ' in query and len(query) > 10:
                    # Coba dengan kata kunci utama saja
                    keywords = [w for w in query.split() if len(w) > 3][:3]
                    if keywords:
                        simpler_query = ' '.join(keywords)
                        st.info(f"Mencoba pencarian dengan query yang disederhanakan: '{simpler_query}'")
                        # Gunakan _direct_search bukan search untuk menghindari rekursi tak terbatas
                        return self._direct_search(simpler_query, top_k)
                
            return results
        except Exception as e:
            st.error(f"Error saat mencari: {e}")
            st.info("Mungkin perlu rebuild index jika error berlanjut.")
            import traceback
            st.error(f"Detail error: {traceback.format_exc()}")
            return []
    
    def generate_rag_prompt(self, query: str, context_length: int = 5) -> str:
        """
        Generate prompt untuk RAG dengan menggabungkan hasil retrieval
        
        Args:
            query: Query pencarian
            context_length: Jumlah konteks yang dimasukkan dalam prompt
            
        Returns:
            String prompt dengan konteks dari dokumen
        """
        try:
            # Cari passages yang relevan
            st.info(f"Mencari informasi relevan untuk: '{query}'")
            retrieved_passages = self.search(query, top_k=context_length)
            
            if not retrieved_passages:
                st.warning("Tidak ditemukan konteks yang relevan dalam basis pengetahuan.")
                
                # Coba pencarian dengan kata kunci yang lebih umum
                more_general_query = " ".join(query.split()[:3])  # Ambil 3 kata pertama saja
                st.info(f"Mencoba dengan query yang lebih umum: '{more_general_query}'")
                retrieved_passages = self.search(more_general_query, top_k=context_length)
                
                if not retrieved_passages:
                    # Masih tidak ada hasil, kembalikan prompt tanpa konteks
                    return f"""
                    Query: {query}
                    
                    PERHATIAN: Tidak ditemukan informasi yang relevan dalam basis pengetahuan dokumen kebijakan PMT.
                    
                    Format jawaban yang HARUS Anda gunakan:

                    1. **Judul Program/Kebijakan yang Direkomendasikan**  
                       [Tuliskan beberapa program beserta kegiatan dan sub kegiatannya yang direkomendasikan berdasarkan dokumen]

                    2. **Kriteria Kelayakan**  
                       [Berikan kriteria berdasarkan pengetahuan umum tentang kebijakan serupa]

                    3. **Manfaat dan Dampak yang Diharapkan**  
                       [Jelaskan manfaat dan dampak berdasarkan pengetahuan umum]

                    4. **Langkah Implementasi**  
                       [Jelaskan tahapan implementasi berdasarkan praktik umum]

                    5. **Dinas Penanggung Jawab dan Kolaborator**  
                       [Sebutkan dinas-dinas yang biasanya bertanggung jawab untuk program sejenis]

                    
                    CATATAN PENTING: Jawaban ini tidak berdasarkan dokumen spesifik dalam basis pengetahuan kebijakan PMT, 
                    melainkan berdasarkan pengetahuan umum. Mohon cantumkan pernyataan ini di awal jawaban Anda.
                    """
            
            # Gabungkan retrieved passages menjadi konteks
            context_items = []
            sources_included = set()
            
            for p in retrieved_passages:
                source = p['source']
                if source not in sources_included:
                    context_items.append(f"--- Dari dokumen '{source}' ---\n{p['text']}")
                    sources_included.add(source)
                else:
                    # Untuk dokumen yang sama, tambahkan tanpa header
                    context_items.append(f"Bagian lain dari '{source}':\n{p['text']}")
            
            context = "\n\n".join(context_items)
            
            # Buat prompt dengan konteks
            prompt = f"""
            Basis pengetahuan dari dokumen kebijakan PMT:
            
            {context}
            
            Berdasarkan dokumen kebijakan di atas, berikan jawaban yang akurat dan komprehensif untuk pertanyaan berikut:
            
            {query}
            
            Format jawaban yang HARUS Anda gunakan:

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

            
            Instruksi penting:
            1. Jawaban Anda harus HANYA berdasarkan informasi yang terdapat dalam dokumen kebijakan di atas
            2. Sebutkan dengan jelas sumber dokumen untuk setiap informasi yang Anda berikan
            3. Jawaban harus mengikuti format struktur di atas, tidak boleh diubah
            4. Jika informasi tentang salah satu bagian tidak tersedia dalam dokumen, tuliskan "Tidak tersedia informasi tentang [bagian] dalam dokumen kebijakan yang dianalisis."
            """
            
            return prompt
            
        except Exception as e:
            st.error(f"Error saat membuat prompt RAG: {e}")
            # Fallback ke prompt tanpa RAG jika terjadi error
            return f"""
            Query: {query}
            
            PERHATIAN: Terjadi error saat mengakses basis pengetahuan dokumen kebijakan PMT.
            
            Format jawaban yang HARUS Anda gunakan:

            1. **Judul Program/Kebijakan yang Direkomendasikan**  
               [Tuliskan beberapa program beserta kegiatan dan sub kegiatannya yang direkomendasikan berdasarkan dokumen]

            2. **Kriteria Kelayakan**  
               [Berikan kriteria berdasarkan pengetahuan umum tentang kebijakan serupa]

            3. **Manfaat dan Dampak yang Diharapkan**  
               [Jelaskan manfaat dan dampak berdasarkan pengetahuan umum]

            4. **Langkah Implementasi**  
               [Jelaskan tahapan implementasi berdasarkan praktik umum]

            5. **Dinas Penanggung Jawab dan Kolaborator**  
               [Sebutkan dinas-dinas yang biasanya bertanggung jawab untuk program sejenis]

            
            CATATAN PENTING: Terjadi error teknis saat mengakses basis pengetahuan. Jawaban ini berdasarkan 
            pengetahuan umum, bukan dokumen spesifik. Mohon cantumkan pernyataan ini di awal jawaban Anda.
            """
    
    def get_policy_recommendation(self, analysis_text: str, target_entity: str, classification: str = None, priority_dimensions: List[str] = None) -> str:
        """
        Dapatkan rekomendasi kebijakan berdasarkan hasil analisis PMT
        
        Args:
            analysis_text: Hasil analisis PMT lengkap
            target_entity: Entitas target (keluarga atau kelompok)
            classification: Klasifikasi kesejahteraan (Miskin, Rentan, Tidak Miskin)
            priority_dimensions: Dimensi prioritas yang perlu ditangani
            
        Returns:
            String rekomendasi kebijakan
        """
        # Buat query untuk pencarian rekomendasi kebijakan
        if priority_dimensions and len(priority_dimensions) > 0:
            dimensions_str = ", ".join(priority_dimensions)
            query = f"rekomendasi kebijakan untuk {classification} dengan masalah utama pada {dimensions_str}"
        else:
            query = f"rekomendasi kebijakan untuk {classification}"
        
        # Generate RAG prompt
        rag_prompt = self.generate_rag_prompt(query)
        
        # Tambahkan analisis PMT dan instruksi tambahan
        full_prompt = f"""
        {rag_prompt}
        
        Hasil analisis PMT untuk {target_entity}:
        {analysis_text[:500]}... [dipersingkat]
        
        Berdasarkan dokumen kebijakan PMT dan hasil analisis di atas, berikan rekomendasi kebijakan yang konkret dan 
        dapat ditindaklanjuti untuk {target_entity}.
        
        Format jawaban yang HARUS Anda gunakan:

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

        
        Pastikan jawaban Anda spesifik dan sesuai dengan hasil analisis PMT untuk {target_entity} dan 
        didukung oleh informasi dari dokumen kebijakan PMT yang relevan. Sebutkan dengan jelas sumber 
        dokumen untuk setiap rekomendasi yang Anda berikan.
        """
        
        return full_prompt

    def rebuild_index(self, chunk_size=None, overlap=None, index_type=None, force=True):
        """
        Metode publik untuk memaksa rebuild index dengan parameter yang bisa dikustomisasi
        
        Args:
            chunk_size: Ukuran chunk baru (opsional)
            overlap: Overlap baru (opsional)
            index_type: Tipe index baru (opsional)
            force: Jika True, paksa rebuild meskipun tidak perlu
        
        Returns:
            float: Kualitas index baru
        """
        # Update parameter jika ada yang diberikan
        if chunk_size:
            self.chunk_size = chunk_size
        if overlap:
            self.overlap = overlap
        if index_type:
            self.index_type = index_type
            
        # Build index
        self._build_index(force_rebuild=force)
        return self.index_quality
        
    def optimize_index(self, test_configs=None):
        """
        Metode untuk mengoptimalkan index dengan mencoba beberapa kombinasi parameter
        
        Args:
            test_configs: List of config dicts untuk mencoba (opsional)
            
        Returns:
            dict: Konfigurasi optimal yang ditemukan
        """
        if test_configs is None:
            # Default konfigurasi untuk diuji
            test_configs = [
                {"chunk_size": 800, "overlap": 150, "index_type": "flat_l2"},
                {"chunk_size": 1000, "overlap": 200, "index_type": "flat_l2"},
                {"chunk_size": 1200, "overlap": 250, "index_type": "flat_l2"},
                {"chunk_size": 1500, "overlap": 300, "index_type": "flat_l2"},
                {"chunk_size": 1000, "overlap": 200, "index_type": "hnsw"},
            ]
        
        st.info("Mulai proses optimasi index...")
        best_quality = 0.0
        best_config = None
        
        for config in test_configs:
            st.info(f"Mencoba konfigurasi: {config}")
            try:
                quality = self.rebuild_index(**config)
                st.info(f"Kualitas index: {quality:.2f}")
                if quality > best_quality:
                    best_quality = quality
                    best_config = config
            except Exception as e:
                st.error(f"Error saat mencoba konfigurasi {config}: {e}")
        
        # Terapkan konfigurasi terbaik
        if best_config:
            st.success(f"Konfigurasi optimal ditemukan: {best_config} dengan kualitas {best_quality:.2f}")
            self.rebuild_index(**best_config)
        else:
            st.warning("Tidak bisa menemukan konfigurasi optimal. Menggunakan konfigurasi default.")
        
        return best_config if best_config else {"chunk_size": self.chunk_size, 
                                             "overlap": self.overlap, 
                                             "index_type": self.index_type}

# Fungsi helper untuk memastikan RAG engine tersedia dan terinisialisasi
@st.cache_resource
def get_rag_engine(chunk_size=1000, overlap=200, index_type="flat_l2"):
    """
    Dapatkan instance RAG Engine yang sudah diinisialisasi
    
    Args:
        chunk_size: Ukuran chunk untuk indexing (default: 1000)
        overlap: Jumlah overlap antar chunk (default: 200)
        index_type: Tipe FAISS index (default: "flat_l2")
        
    Returns:
        RAGEngine instance
    """
    try:
        # Validasi parameter
        chunk_size = int(chunk_size) if chunk_size else 1000
        overlap = int(overlap) if overlap else 200
        index_type = str(index_type).lower() if index_type else "flat_l2"
        
        # Pastikan nilai parameter masuk akal
        if chunk_size <= 0:
            st.warning(f"Nilai chunk_size tidak valid: {chunk_size}, menggunakan default 1000")
            chunk_size = 1000
        if overlap <= 0 or overlap >= chunk_size:
            st.warning(f"Nilai overlap tidak valid: {overlap}, menggunakan default 200")
            overlap = min(200, chunk_size // 5)
        if index_type not in ["flat_l2", "hnsw"]:
            st.warning(f"Tipe index tidak valid: {index_type}, menggunakan default flat_l2")
            index_type = "flat_l2"
        
        # Buat instance RAG Engine dengan parameter yang sudah divalidasi
        return RAGEngine(chunk_size=chunk_size, overlap=overlap, index_type=index_type)
    except Exception as e:
        st.error(f"Error saat membuat instance RAG Engine: {str(e)}")
        # Fallback ke parameter default
        return RAGEngine()