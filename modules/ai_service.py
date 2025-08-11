import os
import streamlit as st
from openai import OpenAI
import requests
import json
import importlib.util

class AIService:
    """Kelas untuk menangani interaksi dengan berbagai layanan AI/LLM."""
    
    def __init__(self):
        """Inisialisasi layanan AI dengan dukungan untuk berbagai provider."""
        # Inisialisasi API keys dari environment variables atau session state
        self.openai_api_key = st.session_state.get('openai_api_key', os.environ.get('OPENAI_API_KEY', ''))
        self.gemini_api_key = st.session_state.get('gemini_api_key', os.environ.get('GOOGLE_API_KEY', ''))
        self.deepseek_api_key = st.session_state.get('deepseek_api_key', os.environ.get('DEEPSEEK_API_KEY', ''))
        
        # Inisialisasi clients
        self.openai_client = None
        
        # PENTING: Inisialisasi atribut providers
        self.providers = ["OpenAI", "Gemini", "DeepSeek"]
        
        # Models per provider
        self.available_models = {
            "OpenAI": {
                "GPT-4o": "gpt-4o",
                "GPT-4-Turbo": "gpt-4-turbo",
                "GPT-3.5-Turbo": "gpt-3.5-turbo",
                "PMT Model (Fine-tuned)": "ft:gpt-4.1-mini-2025-04-14:sumedang-ai:sumedangai2:BtsPOWrg"
            },
            "Gemini": {
                "Gemini 2.0 Flash": "gemini-2.0-flash",
                "Gemini 1.5 Pro": "gemini-1.5-pro",
                "Gemini Vertex AI": "projects/841001393080/locations/us-central1/endpoints/5894434557507141632"
            },
            "DeepSeek": {
                "DeepSeek Coder": "deepseek-coder",
                "DeepSeek Chat": "deepseek-chat"
            }
        }
        
        # Inisialisasi OpenAI client jika API key tersedia
        if self.openai_api_key:
            try:
                self.openai_client = OpenAI(api_key=self.openai_api_key)
            except Exception as e:
                st.error(f"Gagal menginisialisasi klien OpenAI: {e}")
    
    def get_providers(self):
        """Mendapatkan daftar provider yang tersedia."""
        return self.providers
    
    def get_models_for_provider(self, provider):
        """Mendapatkan daftar model yang tersedia untuk provider tertentu."""
        return list(self.available_models.get(provider, {}).keys())
    
    def get_model_id(self, provider, model_name):
        """Mendapatkan ID model dari provider dan nama model."""
        return self.available_models.get(provider, {}).get(model_name, "")
    
    def get_response(self, prompt_text, provider="OpenAI", model_name=None):
        """
        Mengirimkan prompt ke API LLM yang dipilih dan mengembalikan respons.
        
        Args:
            prompt_text: Teks prompt untuk dikirim ke API
            provider: Provider LLM yang digunakan (OpenAI, Gemini, DeepSeek)
            model_name: Nama model yang digunakan
            
        Returns:
            str: Teks respons dari model AI
        """
        # Debug untuk melihat provider dan model yang digunakan
        print(f"DEBUG AI Service - Using provider: {provider}, model: {model_name}")
        
        if provider == "OpenAI":
            return self._get_openai_response(prompt_text, model_name)
        elif provider == "Gemini":
            return self._get_gemini_response(prompt_text, model_name)
        elif provider == "DeepSeek":
            return self._get_deepseek_response(prompt_text, model_name)
        else:
            return f"Provider '{provider}' tidak didukung."
    
    def _get_openai_response(self, prompt_text, model_name=None):
        """Mendapatkan respons dari OpenAI."""
        if not self.openai_client:
            return "OpenAI API client tidak terinisialisasi. Periksa API key Anda."
        
        # Jika model tidak ditentukan, gunakan model default
        if not model_name or model_name not in self.available_models["OpenAI"].keys():
            model_name = "GPT-3.5-Turbo"
            print(f"Model name not found in OpenAI models, using default: {model_name}")
        
        model_id = self.available_models["OpenAI"][model_name]
        print(f"Using OpenAI model: {model_name} (ID: {model_id})")
        
        try:
            response = self.openai_client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "user", "content": prompt_text},
                ],
                stream=False
            )
            return response.choices[0].message.content
        except Exception as e:
            st.error(f"Gagal mendapatkan respons dari OpenAI: {e}")
            return f"Error saat memanggil OpenAI API: {e}"
    
    def _get_gemini_response(self, prompt_text, model_name=None):
        """Mendapatkan respons dari Google Gemini."""
        if not self.gemini_api_key and model_name != "Gemini Vertex AI":
            return "Gemini API key tidak dikonfigurasi. Periksa API key Anda."
        
        try:
            # Jika model adalah Vertex AI, gunakan metode khusus
            if model_name == "Gemini Vertex AI":
                return self.generate_vertex_response(prompt_text)
            
            # Jika package google.generativeai tidak diinstal, gunakan implementasi fallback dengan requests
            import importlib.util
            if importlib.util.find_spec("google.generativeai") is not None:
                import google.generativeai as genai
                
                # Jika model tidak ditentukan, gunakan model default
                if not model_name or model_name not in self.available_models["Gemini"].keys():
                    model_name = "Gemini 1.5 Pro"
                    print(f"Model name not found in Gemini models, using default: {model_name}")
                
                model_id = self.available_models["Gemini"][model_name]
                print(f"Using Gemini model: {model_name} (ID: {model_id})")
                
                genai.configure(api_key=self.gemini_api_key)
                model = genai.GenerativeModel(model_id)
                response = model.generate_content(prompt_text)
                return response.text
            else:
                # Fallback using REST API directly
                return self._get_gemini_response_fallback(prompt_text, model_name)
        except Exception as e:
            st.error(f"Gagal mendapatkan respons dari Gemini: {e}")
            return f"Error saat memanggil Gemini API: {e}"
    
    def _get_gemini_response_fallback(self, prompt_text, model_name=None):
        """Fallback untuk Gemini menggunakan requests langsung."""
        if not model_name or model_name not in self.available_models["Gemini"].keys():
            model_name = "Gemini Pro"
        
        model_id = self.available_models["Gemini"][model_name]
        
        url = f"https://generativelanguage.googleapis.com/v1/models/{model_id}:generateContent"
        headers = {
            "Content-Type": "application/json"
        }
        params = {
            "key": self.gemini_api_key
        }
        data = {
            "contents": [{"parts": [{"text": prompt_text}]}]
        }
        
        try:
            response = requests.post(url, headers=headers, params=params, json=data)
            response.raise_for_status()
            result = response.json()
            return result["candidates"][0]["content"]["parts"][0]["text"]
        except Exception as e:
            return f"Error menggunakan Gemini API: {e}"
    
    @st.cache_resource(show_spinner=False)
    def generate(_self):
        """Mendapatkan client Vertex AI untuk Gemini model."""
        try:
            from google import genai
            from google.genai import types
            import os
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "D:/TESIS/RAG test 8/.venv/pmt.json"

            client = genai.Client(
                vertexai=True,
                project="841001393080",
                location="us-central1",
            )
            return client
        except ImportError as e:
            st.error(f"Failed to import google.generativeai: {e}")
            return None
            
    def generate_vertex_response(self, prompt_text):
        """Mendapatkan respons dari Vertex AI Gemini model."""
        try:
            from google import genai
            from google.genai import types
            
            client = AIService.generate(_self=None)
            if not client:
                return "Gagal menginisialisasi Vertex AI client. Periksa instalasi library."
                
            # Model endpoint dari Vertex AI
            model = "projects/841001393080/locations/us-central1/endpoints/5894434557507141632"
            
            # Membuat content dengan prompt user
            contents = [
                types.Content(
                    role="user",
                    parts=[types.Part(text=prompt_text)]
                )
            ]
            
            # Konfigurasi generasi konten
            generate_content_config = types.GenerateContentConfig(
                temperature=1,
                top_p=0.95,
                max_output_tokens=8192,
                safety_settings=[
                    types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="OFF"),
                    types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="OFF"),
                    types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="OFF"),
                    types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="OFF"),
                ],
            )
            
            # Generate response dari model (non-streaming untuk kompatibilitas dengan sistem yang ada)
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=generate_content_config,
            )
            
            # Mengembalikan teks dari respons
            if hasattr(response, 'text'):
                return response.text
            elif hasattr(response, 'candidates') and response.candidates:
                return response.candidates[0].content.parts[0].text
            else:
                # Fallback jika struktur respons berbeda
                return str(response)
        except Exception as e:
            st.error(f"Gagal mendapatkan respons dari Vertex AI: {e}")
            return f"Error saat memanggil Vertex AI: {e}"

    def _get_deepseek_response(self, prompt_text, model_name=None):
        """Mendapatkan respons dari DeepSeek."""
        if not self.deepseek_api_key:
            return "DeepSeek API key tidak dikonfigurasi. Periksa API key Anda."
        
        # Jika model tidak ditentukan, gunakan model default
        if not model_name or model_name not in self.available_models["DeepSeek"].keys():
            model_name = "DeepSeek Chat"
            print(f"Model name not found in DeepSeek models, using default: {model_name}")
        
        model_id = self.available_models["DeepSeek"][model_name]
        print(f"Using DeepSeek model: {model_name} (ID: {model_id})")
        
        # API endpoint DeepSeek (sesuaikan dengan dokumentasi resmi)
        api_url = "https://api.deepseek.com/v1/chat/completions"
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.deepseek_api_key}"
        }
        
        data = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt_text}]
        }
        
        try:
            response = requests.post(api_url, headers=headers, json=data)
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            st.error(f"Gagal mendapatkan respons dari DeepSeek: {e}")
            return f"Error saat memanggil DeepSeek API: {e}"
    
    def update_api_keys(self, openai_key=None, gemini_key=None, deepseek_key=None):
        """
        Memperbarui API keys dan reinisialisasi clients jika diperlukan.
        
        Returns:
            bool: True jika berhasil diperbarui
        """
        updated = False
        
        # Update OpenAI API key
        if openai_key and openai_key != self.openai_api_key:
            self.openai_api_key = openai_key
            try:
                self.openai_client = OpenAI(api_key=openai_key)
                updated = True
            except Exception as e:
                st.error(f"Gagal menginisialisasi klien OpenAI: {e}")
                return False
        
        # Update Gemini API key
        if gemini_key and gemini_key != self.gemini_api_key:
            self.gemini_api_key = gemini_key
            updated = True
        
        # Update DeepSeek API key
        if deepseek_key and deepseek_key != self.deepseek_api_key:
            self.deepseek_api_key = deepseek_key
            updated = True
        
        return updated
        
    def generate_vertex_response_stream(self, prompt_text):
        """Mendapatkan respons streaming dari Vertex AI Gemini model."""
        try:
            from google import genai
            from google.genai import types
            
            client = AIService.generate(_self=None)
            if not client:
                yield "Gagal menginisialisasi Vertex AI client. Periksa instalasi library."
                return
                
            # Model endpoint dari Vertex AI
            model = "projects/841001393080/locations/us-central1/endpoints/5894434557507141632"
            
            # Membuat content dengan prompt user
            contents = [
                types.Content(
                    role="user",
                    parts=[types.Part(text=prompt_text)]
                )
            ]
            
            # Konfigurasi generasi konten
            generate_content_config = types.GenerateContentConfig(
                temperature=1,
                top_p=0.95,
                max_output_tokens=8192,
                safety_settings=[
                    types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="OFF"),
                    types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="OFF"),
                    types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="OFF"),
                    types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="OFF"),
                ],
            )
            
            # Generate response stream dari model
            response_stream = client.models.generate_content_stream(
                model=model,
                contents=contents,
                config=generate_content_config,
            )
            
            # Yield text dari response stream
            for response in response_stream:
                if hasattr(response, 'text'):
                    yield response.text
                elif hasattr(response, 'candidates') and response.candidates and hasattr(response.candidates[0].content, 'parts'):
                    for part in response.candidates[0].content.parts:
                        if hasattr(part, 'text'):
                            yield part.text
        except Exception as e:
            yield f"Error saat memanggil Vertex AI: {e}"
    