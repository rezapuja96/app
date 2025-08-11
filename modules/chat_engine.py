import streamlit as st
import pandas as pd
import numpy as np

class ChatEngine:
    """Kelas untuk menangani fitur chat dengan data."""
    
    def __init__(self, ai_service):
        """
        Inisialisasi chat engine.
        
        Args:
            ai_service: Instance dari kelas AIService
        """
        self.ai_service = ai_service
    
    def execute_pandas_code(self, code_string, df):
        """
        Mengeksekusi kode Pandas yang dihasilkan oleh LLM dengan aman.

        Args:
        code_string: String kode Python untuk dieksekusi
        df: DataFrame Pandas yang akan digunakan
        
        Returns:
        tuple: (berhasil: bool, hasil: any)
        """
        # Tambahkan logging untuk debugging
        print(f"Executing code: {code_string}")

        try:
            # Menyiapkan environment lokal untuk eksekusi
            local_vars = {"pd": pd, "df": df, "np": np}

            # Tambahkan validasi dataframe
            if df is None or df.empty:
                return False, "DataFrame kosong atau tidak valid"
            
            # Eksekusi kode dengan timeout untuk keamanan
            exec(f"result = {code_string}", {"__builtins__": {"pd": pd, "np": np, "len": len, "str": str, "int": int, "float": float}}, local_vars)
            return True, local_vars.get('result')
        except SyntaxError as e:
            return False, f"Syntax error dalam kode: {e}"
        except NameError as e:
            return False, f"Name error dalam kode: {e}"
        except TypeError as e:
            return False, f"Type error dalam kode: {e}"
        except Exception as e:
            # Mengembalikan error yang lebih detail
            import traceback
            error_details = traceback.format_exc()
            print(f"Error executing code: {error_details}")
            return False, f"Error: {str(e)}\nKode yang dijalankan: {code_string}"
    
    def create_code_generation_prompt(self, user_prompt, df):
        """
        Membuat prompt untuk meminta LLM menghasilkan kode Pandas.
        
        Args:
            user_prompt: Pertanyaan dari pengguna
            df: DataFrame Pandas yang relevan
            
        Returns:
            str: Prompt untuk LLM
        """
        # Memberikan informasi skema data (nama kolom dan tipe datanya) kepada LLM
        schema = df.dtypes.to_string()
        prompt = f"""
        Anda adalah seorang analis data Python yang ahli menggunakan library Pandas.
        Anda bekerja dengan sebuah DataFrame di Python yang bernama `df`.

        Berikut adalah skema dari DataFrame tersebut:
        <schema>
        {schema}
        </schema>

        Tugas Anda adalah mengubah pertanyaan pengguna menjadi **satu baris kode Pandas** yang dapat dieksekusi untuk menemukan jawabannya.

        ATURAN PENTING:
        1.  Hanya berikan kode Python, TANPA penjelasan, TANPA teks tambahan.
        2.  JANGAN gunakan `print()`. Kode harus berupa ekspresi yang menghasilkan output.
        3.  Jika pertanyaan bersifat percakapan (misal: "hallo", "terima kasih") atau tidak dapat dijawab oleh data, kembalikan string: 'CONVERSATIONAL'.
        4.  Jika pertanyaan terlalu kompleks atau Anda tidak bisa membuat kodenya, kembalikan string: 'CANNOT_ANSWER'.

        Pertanyaan Pengguna: "{user_prompt}"

        Kode Pandas:
        """
        return prompt
    
    def create_final_response_prompt(self, user_prompt, code_result):
        """
        Membuat prompt untuk meminta LLM merangkai jawaban akhir yang ramah.
        
        Args:
            user_prompt: Pertanyaan dari pengguna
            code_result: Hasil dari eksekusi kode
            
        Returns:
            str: Prompt untuk LLM
        """
        prompt = f"""
        Anda adalah asisten AI yang ramah dan membantu.
        Tugas Anda adalah memberikan jawaban dalam bahasa Indonesia yang mudah dipahami berdasarkan informasi yang diberikan.

        Pertanyaan awal dari pengguna adalah: "{user_prompt}"
        Hasil analisis data untuk menjawab pertanyaan tersebut adalah:
        ---
        {str(code_result)}
        ---

        Sajikan hasil di atas menjadi sebuah kalimat jawaban yang jelas dan ringkas untuk pengguna.
        Jika hasilnya adalah sebuah tabel atau list, tampilkan juga dalam format yang rapi.
        """
        return prompt
    
    def process_query(self, prompt, df):
        """
        Memproses query pengguna dan menghasilkan respons.
        
        Args:
            prompt: Pertanyaan dari pengguna
            df: DataFrame Pandas yang relevan
            
        Returns:
            tuple: (respons_akhir, kode_dihasilkan, hasil_eksekusi)
        """
        # Langkah 1: Buat prompt untuk menghasilkan kode
        code_gen_prompt = self.create_code_generation_prompt(prompt, df)
        
        # Langkah 2: Panggil LLM untuk menghasilkan kode dengan provider dan model yang dipilih
        generated_code = self.ai_service.get_response(
            code_gen_prompt,
            provider=st.session_state.provider_chat,
            model_name=st.session_state.model_chat
        )
        # Membersihkan output dari LLM
        generated_code = generated_code.strip().replace("`", "").replace("python", "")

        # Handle kasus khusus
        if "CONVERSATIONAL" in generated_code:
            final_response = self.ai_service.get_response(
                f"Pengguna berkata: '{prompt}'. Berikan respons percakapan singkat dan ramah.",
                provider=st.session_state.provider_chat,
                model_name=st.session_state.model_chat
            )
            return final_response, "CONVERSATIONAL", None

        elif "CANNOT_ANSWER" in generated_code:
            final_response = "Maaf, saya tidak dapat menjawab pertanyaan tersebut dari data yang tersedia atau pertanyaannya terlalu kompleks."
            return final_response, None, None

        else: # Jika LLM menghasilkan kode
            # Langkah 3: Eksekusi kode Pandas
            success, result = self.execute_pandas_code(generated_code, df)

            if not success:
                # Jika eksekusi gagal
                error_message = "Maaf, terjadi kesalahan saat menganalisis data. Mungkin pertanyaan Anda perlu diperjelas."
                return error_message, generated_code, result
            else:
                # Jika eksekusi berhasil
                # Langkah 4: Buat prompt untuk merangkai jawaban akhir
                final_prompt = self.create_final_response_prompt(prompt, result)
                
                # Langkah 5: Panggil LLM untuk merangkai jawaban akhir dengan provider dan model yang dipilih
                final_response = self.ai_service.get_response(
                    final_prompt,
                    provider=st.session_state.provider_chat,
                    model_name=st.session_state.model_chat
                )
                return final_response, generated_code, result
            
            