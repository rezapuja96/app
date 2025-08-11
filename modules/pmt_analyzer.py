import streamlit as st
import pandas as pd
import numpy as np
import re
from modules.visualization import DataVisualizer
from modules.rag_engine import get_rag_engine

class PMTAnalyzer:
    """Kelas untuk analisis Proxy Mean Test (PMT)."""
    
    @staticmethod
    def parse_pmt_summary(analysis_text):
        """
        Mem-parsing teks output dari LLM untuk mengekstrak jumlah keluarga 
        berdasarkan kategori kesejahteraan.
        
        Args:
            analysis_text: Teks hasil analisis dari LLM
            
        Returns:
            dict: Dictionary berisi jumlah keluarga per kategori kesejahteraan
        """
        summary = {
            'Miskin': 0,
            'Rentan': 0,
            'Tidak Miskin': 0
        }
        try:
            # Menggunakan regular expression untuk menemukan angka setelah label
            miskin_match = re.search(r"Jumlah Keluarga Miskin:\s*(\d+)", analysis_text)
            if miskin_match:
                summary['Miskin'] = int(miskin_match.group(1))

            rentan_match = re.search(r"Jumlah Keluarga Rentan:\s*(\d+)", analysis_text)
            if rentan_match:
                summary['Rentan'] = int(rentan_match.group(1))

            tidak_miskin_match = re.search(r"Jumlah Keluarga Tidak Miskin:\s*(\d+)", analysis_text)
            if tidak_miskin_match:
                summary['Tidak Miskin'] = int(tidak_miskin_match.group(1))
                
        except Exception as e:
            # Jika parsing gagal, kembalikan nilai default
            print(f"Error parsing PMT summary: {e}")
            
        return summary

    @staticmethod
    def calculate_pmt_local(data, indicators, dimension_mapping, score_mapping):
        """
        Menghitung skor PMT untuk satu baris data (satu keluarga) menggunakan pemetaan dinamis.
        
        Args:
            data: Data keluarga (satu baris DataFrame)
            indicators: List indikator yang dipilih
            dimension_mapping: Pemetaan indikator ke dimensi
            score_mapping: Pemetaan nilai indikator ke skor
            
        Returns:
            tuple: (skor total, klasifikasi, detail perhitungan)
        """
        dimension_weights = {
        'Perumahan & Aset': 0.30,
        'Sanitasi & Air': 0.20,
        'Energi & Listrik': 0.10,
        'Kesehatan': 0.15,
        'Pendidikan & Pekerjaan': 0.25,
        }
        
        dimension_scores = {dim: [] for dim in dimension_weights}
        calculation_details = []

        for indicator in indicators:
            if indicator in data:
                value = data[indicator]
                dimension = dimension_mapping.get(indicator)
                
                if dimension and dimension != 'Lainnya':
                    score = score_mapping.get(indicator, {}).get(str(value), 3)
                    
                    dimension_scores[dimension].append(score)
                    calculation_details.append({
                        'Indikator': indicator, 'Kondisi': value, 'Dimensi': dimension, 'Skor': score
                    })

        total_score = 0
        for dimension, scores in dimension_scores.items():
            if scores:
                avg_score_dim = np.mean(scores)
                weighted_score = avg_score_dim * dimension_weights[dimension]
                total_score += weighted_score

        if total_score > 3.0: classification = 'Miskin'
        elif 2.5 <= total_score <= 3.0: classification = 'Rentan'
        else: classification = 'Tidak Miskin'
            
        return total_score, classification, calculation_details

    @staticmethod
    def run_local_pmt_analysis(df, analysis_mode, selected_indicators, selected_id_column, 
                              dimension_mapping, score_mapping, selected_family_id=None, 
                              selected_group_col=None, selected_group=None):
        """
        Menjalankan analisis PMT lokal.
        
        Args:
            df: DataFrame berisi data
            analysis_mode: Mode analisis ("Per Keluarga" atau "Per Kelompok")
            selected_indicators: List indikator yang dipilih
            selected_id_column: Kolom ID keluarga
            dimension_mapping: Pemetaan indikator ke dimensi
            score_mapping: Pemetaan nilai indikator ke skor
            selected_family_id: ID keluarga yang dipilih (untuk mode "Per Keluarga")
            selected_group_col: Kolom pengelompokan (untuk mode "Per Kelompok")
            selected_group: Nilai kelompok yang dipilih (untuk mode "Per Kelompok")
            
        Returns:
            None (menampilkan hasil melalui Streamlit)
        """
        if analysis_mode == "Per Keluarga":
            family_data = df[df[selected_id_column] == selected_family_id].iloc[0]
            score, classification, details = PMTAnalyzer.calculate_pmt_local(
                family_data, selected_indicators, dimension_mapping, score_mapping)

            st.subheader(f"Hasil Perhitungan PMT Lokal untuk: {selected_family_id}")
            col1, col2 = st.columns(2)
            col1.metric("Skor PMT", f"{score:.2f}")
            col2.metric("Klasifikasi", classification)
            
            with st.expander("Detail Perhitungan"):
                st.dataframe(pd.DataFrame(details))
                
            # Tambahkan tombol untuk mendapatkan rekomendasi kebijakan
            if st.button("Dapatkan Rekomendasi Kebijakan"):
                with st.spinner("Menganalisis data dan menghasilkan rekomendasi kebijakan..."):
                    policy_recommendation = PMTAnalyzer.get_policy_recommendation_for_family(
                        family_id=selected_family_id,
                        score=score,
                        classification=classification,
                        details=details
                    )
                    st.subheader("Rekomendasi Kebijakan")
                    st.markdown(policy_recommendation)

        else: # Per Kelompok
            group_data = df[df[selected_group_col].astype(str) == selected_group]
            results = []
            for _, row in group_data.iterrows():
                score, classification, _ = PMTAnalyzer.calculate_pmt_local(
                    row, selected_indicators, dimension_mapping, score_mapping)
                results.append({
                    selected_id_column: row[selected_id_column],
                    'Skor PMT': score,
                    'Klasifikasi Kesejahteraan': classification
                })
            
            results_df = pd.DataFrame(results)
            summary = results_df['Klasifikasi Kesejahteraan'].value_counts().reindex(
                ['Miskin', 'Rentan', 'Tidak Miskin']).fillna(0).astype(int)
            
            st.subheader(f"Hasil Perhitungan PMT Lokal untuk Kelompok: {selected_group}")
            DataVisualizer.plot_pmt_results(summary.to_dict(), selected_group)

            st.markdown("#### Ringkasan Agregat")
            st.write(f"- **Jumlah Keluarga Miskin:** {summary.get('Miskin', 0)}")
            st.write(f"- **Jumlah Keluarga Rentan:** {summary.get('Rentan', 0)}")
            st.write(f"- **Jumlah Keluarga Tidak Miskin:** {summary.get('Tidak Miskin', 0)}")
            st.write(f"- **Total Keluarga Dianalisis:** {len(results_df)}")
            
            st.markdown("#### Daftar Detail Keluarga")
            st.dataframe(results_df)
            
            # Tambahkan tombol untuk mendapatkan rekomendasi kebijakan untuk kelompok
            if st.button("Dapatkan Rekomendasi Kebijakan untuk Kelompok"):
                with st.spinner("Menganalisis data dan menghasilkan rekomendasi kebijakan untuk kelompok..."):
                    # Kumpulkan semua detail perhitungan dari kelompok
                    all_details = []
                    for _, row in group_data.iterrows():
                        _, _, details = PMTAnalyzer.calculate_pmt_local(
                            row, selected_indicators, dimension_mapping, score_mapping)
                        all_details.extend(details)
                    
                    policy_recommendation = PMTAnalyzer.get_policy_recommendation_for_group(
                        group_name=selected_group,
                        summary=summary,
                        results_df=results_df,
                        calculation_details=all_details
                    )
                    st.subheader("Rekomendasi Kebijakan untuk Kelompok")
                    st.markdown(policy_recommendation)
    
    @staticmethod
    def get_policy_recommendation_for_family(family_id, score, classification, details):
        """
        Menghasilkan rekomendasi kebijakan untuk satu keluarga berdasarkan hasil analisis PMT.
        
        Args:
            family_id: ID keluarga yang dianalisis
            score: Skor PMT keluarga
            classification: Klasifikasi kesejahteraan (Miskin, Rentan, atau Tidak Miskin)
            details: Detail perhitungan PMT dengan indikator dan skor per dimensi
            
        Returns:
            str: Rekomendasi kebijakan dalam format Markdown
        """
        # Mengidentifikasi dimensi prioritas berdasarkan detail perhitungan
        # Semakin tinggi skor, semakin bermasalah dimensi tersebut
        dimension_scores = {}
        for item in details:
            dimension = item['Dimensi']
            if dimension not in dimension_scores:
                dimension_scores[dimension] = []
            dimension_scores[dimension].append(item['Skor'])
        
        # Menghitung rata-rata skor untuk setiap dimensi
        avg_dimension_scores = {}
        for dimension, scores in dimension_scores.items():
            avg_dimension_scores[dimension] = sum(scores) / len(scores)
        
        # Mengidentifikasi 2 dimensi prioritas dengan skor tertinggi
        priority_dimensions = sorted(avg_dimension_scores.items(), key=lambda x: x[1], reverse=True)[:2]
        priority_dimensions = [dim for dim, _ in priority_dimensions]
        
        # Buat ringkasan analisis yang detail untuk input RAG
        analysis_summary = f"""
        ## Hasil Analisis PMT untuk Keluarga {family_id}
        
        **Skor PMT:** {score:.2f}
        **Klasifikasi Kesejahteraan:** {classification}
        
        **Detail Analisis per Dimensi:**
        """
        
        for dimension, avg_score in avg_dimension_scores.items():
            priority_mark = "⚠️ PRIORITAS" if dimension in priority_dimensions else ""
            analysis_summary += f"\n- Dimensi {dimension}: Skor rata-rata {avg_score:.2f} {priority_mark}"
            
            # Menambahkan detail indikator untuk dimensi ini
            indicators_in_dimension = [d for d in details if d['Dimensi'] == dimension]
            for indicator in indicators_in_dimension:
                analysis_summary += f"\n  - {indicator['Indikator']}: {indicator['Kondisi']} (Skor: {indicator['Skor']})"
        
        # Mengakses RAG engine untuk mendapatkan rekomendasi kebijakan
        rag_engine = get_rag_engine()
        
        # Menggunakan metode get_policy_recommendation dari RAG engine dengan
        # mengirimkan hasil analisis PMT yang lengkap
        prompt = rag_engine.get_policy_recommendation(
            analysis_text=analysis_summary,
            target_entity=f"Keluarga {family_id}",
            classification=classification,
            priority_dimensions=priority_dimensions
        )
        
        # Seharusnya hasil dari prompt ini akan dikirim ke LLM untuk diproses
        # Untuk sementara, kita kembalikan prompt-nya sebagai contoh
        return f"""
        {prompt}
        """
        # Dalam implementasi sebenarnya:
        # return vertex_ai_client.generate_text(prompt)
        
    @staticmethod
    def get_policy_recommendation_for_group(group_name, summary, results_df, calculation_details):
        """
        Menghasilkan rekomendasi kebijakan untuk kelompok berdasarkan hasil analisis PMT.
        
        Args:
            group_name: Nama kelompok yang dianalisis
            summary: Ringkasan hasil klasifikasi (jumlah keluarga per klasifikasi)
            results_df: DataFrame berisi hasil analisis PMT per keluarga
            calculation_details: Gabungan detail perhitungan dari seluruh keluarga dalam kelompok
            
        Returns:
            str: Rekomendasi kebijakan dalam format Markdown
        """
        # Menghitung persentase untuk setiap kategori kesejahteraan
        total_families = len(results_df)
        percentages = {
            'Miskin': (summary.get('Miskin', 0) / total_families) * 100 if total_families > 0 else 0,
            'Rentan': (summary.get('Rentan', 0) / total_families) * 100 if total_families > 0 else 0,
            'Tidak Miskin': (summary.get('Tidak Miskin', 0) / total_families) * 100 if total_families > 0 else 0
        }
        
        # Mengidentifikasi dimensi-dimensi yang bermasalah pada kelompok
        dimension_scores = {}
        for item in calculation_details:
            dimension = item['Dimensi']
            if dimension not in dimension_scores:
                dimension_scores[dimension] = []
            dimension_scores[dimension].append(item['Skor'])
        
        # Menghitung rata-rata skor untuk setiap dimensi
        avg_dimension_scores = {}
        for dimension, scores in dimension_scores.items():
            avg_dimension_scores[dimension] = sum(scores) / len(scores)
        
        # Mengidentifikasi 2 dimensi prioritas dengan skor tertinggi
        priority_dimensions = sorted(avg_dimension_scores.items(), key=lambda x: x[1], reverse=True)[:2]
        priority_dimensions = [dim for dim, _ in priority_dimensions]
        
        # Membuat ringkasan analisis yang detail untuk input RAG
        analysis_summary = f"""
        ## Hasil Analisis PMT untuk Kelompok {group_name}
        
        **Total Keluarga Dianalisis:** {total_families}
        
        **Ringkasan Klasifikasi Kesejahteraan:**
        - Keluarga Miskin: {summary.get('Miskin', 0)} ({percentages['Miskin']:.1f}%)
        - Keluarga Rentan: {summary.get('Rentan', 0)} ({percentages['Rentan']:.1f}%)
        - Keluarga Tidak Miskin: {summary.get('Tidak Miskin', 0)} ({percentages['Tidak Miskin']:.1f}%)
        
        **Analisis per Dimensi:**
        """
        
        for dimension, avg_score in avg_dimension_scores.items():
            priority_mark = "⚠️ PRIORITAS" if dimension in priority_dimensions else ""
            analysis_summary += f"\n- Dimensi {dimension}: Skor rata-rata {avg_score:.2f} {priority_mark}"
        
        # Menentukan klasifikasi dominan kelompok
        dominant_classification = max(summary.items(), key=lambda x: x[1])[0] if summary else "Tidak Tersedia"
        
        # Mengakses RAG engine untuk mendapatkan rekomendasi kebijakan
        rag_engine = get_rag_engine()
        
        # Menggunakan metode get_policy_recommendation dari RAG engine dengan
        # mengirimkan hasil analisis PMT kelompok yang lengkap
        prompt = rag_engine.get_policy_recommendation(
            analysis_text=analysis_summary,
            target_entity=f"Kelompok {group_name}",
            classification=dominant_classification,
            priority_dimensions=priority_dimensions
        )
        
        # Seharusnya hasil dari prompt ini akan dikirim ke LLM untuk diproses
        # Untuk sementara, kita kembalikan prompt-nya sebagai contoh
        return f"""
        {prompt}
        """
        # Dalam implementasi sebenarnya:
        # return vertex_ai_client.generate_text(prompt)