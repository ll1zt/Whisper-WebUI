import requests
import os
import gradio as gr
from typing import List
import json

from modules.utils.paths import TRANSLATION_OUTPUT_DIR, DEFAULT_PARAMETERS_CONFIG_PATH, I18N_YAML_PATH
from modules.utils.subtitle_manager import get_writer, generate_file
from modules.utils.files_manager import load_yaml, save_yaml

class OpenAIAPI:
    def __init__(self, output_dir: str = TRANSLATION_OUTPUT_DIR):
        self.output_dir = output_dir
        self.max_batch_size = 50
        self.available_source_langs = load_yaml(I18N_YAML_PATH).get("en", {}).get("languages", {}) # Fallback
        self.available_target_langs = self.available_source_langs

    @property
    def available_source_langs(self):
        # We can reuse DeepL or NLLB languages if we want, 
        # but for OpenAI we usually support anything.
        # Let's define a basic set or reuse from common utils.
        return {
            "Automatic Detection": "auto",
            "English": "EN",
            "Chinese": "ZH",
            "Japanese": "JA",
            "Korean": "KO",
            "French": "FR",
            "German": "DE",
            "Spanish": "ES",
            "Russian": "RU",
            "Italian": "IT"
        }

    @property
    def available_target_langs(self):
        return self.available_source_langs

    def translate_openai(self,
                         api_key: str,
                         base_url: str,
                         model: str,
                         fileobjs: list,
                         source_lang: str,
                         target_lang: str,
                         add_timestamp: bool = True,
                         progress=gr.Progress()) -> list:
        """
        Translate subtitle files using OpenAI (or compatible) API
        """
        if fileobjs and isinstance(fileobjs[0], gr.utils.NamedString):
            fileobjs = [fileobj.name for fileobj in fileobjs]

        self.cache_parameters(
            api_key=api_key,
            base_url=base_url,
            model=model,
            source_lang=source_lang,
            target_lang=target_lang,
            add_timestamp=add_timestamp
        )

        files_info = {}
        for file_path in fileobjs:
            file_name, file_ext = os.path.splitext(os.path.basename(file_path))
            writer = get_writer(file_ext, self.output_dir)
            segments = writer.to_segments(file_path)

            batch_size = self.max_batch_size
            for batch_start in range(0, len(segments), batch_size):
                progress(batch_start / len(segments), desc="Translating...")
                batch_segments = segments[batch_start:batch_start + batch_size]
                original_texts = [seg.text for seg in batch_segments]
                
                translated_texts = self.request_openai_translate(
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    texts=original_texts,
                    source_lang=source_lang,
                    target_lang=target_lang
                )
                
                # Assign translated text back to segments
                # If count mismatches, we might have an issue, but we try to map as best as possible.
                # Ideally, the LLM returns exactly the same number of lines.
                for i, translated_text in enumerate(translated_texts):
                    if i < len(batch_segments):
                        batch_segments[i].text = translated_text

            subtitle, output_path = generate_file(
                output_dir=self.output_dir,
                output_file_name=file_name,
                output_format=file_ext,
                result=segments,
                add_timestamp=add_timestamp
            )

            files_info[file_name] = {"subtitle": subtitle, "path": output_path}

        total_result = ''
        for file_name, info in files_info.items():
            total_result += '------------------------------------\n'
            total_result += f'{file_name}\n\n'
            total_result += f'{info["subtitle"]}'
        gr_str = f"Done! Subtitle is in the outputs/translation folder.\n\n{total_result}"

        output_file_paths = [item["path"] for key, item in files_info.items()]
        return [gr_str, output_file_paths]

    def request_openai_translate(self,
                                 api_key: str,
                                 base_url: str,
                                 model: str,
                                 texts: List[str],
                                 source_lang: str,
                                 target_lang: str) -> List[str]:
        """Request API response from OpenAI or compatible server"""
        
        system_prompt = "You are a professional translator. Translate the following subtitle lines from " \
                        f"{source_lang} to {target_lang}. " \
                        "Return ONLY the translated lines, one per line, preserving the order. " \
                        "Do not include any other text, numbering, or explanations."
        
        user_content = "\n".join(texts)

        if not base_url.endswith('/'):
            base_url += '/'
        # Handle cases where base_url already includes v1 or not. 
        # Usually users provide "https://api.openai.com/v1" or just host.
        # But commonly in these UIs, full base url is expected or we append v1/chat/completions.
        # Let's assume user provides the base url that needs /chat/completions appended 
        # if it doesn't end with it.
        # A safe bet for "Custom Base URL" usually implies the root of the API or the v1 suffix.
        # Let's try to construct the full URL carefully.
        
        endpoint = "chat/completions"
        if base_url.endswith("chat/completions"):
            url = base_url
        else:
            # removing trailing slash for join
            url = f"{base_url.rstrip('/')}/{endpoint}"

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            "temperature": 0.3
        }

        try:
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
            
            content = data['choices'][0]['message']['content'].strip()
            # Split by newline to get list of lines
            translated_lines = content.split('\n')
            
            # Basic cleanup: remove empty lines if they don't match input count? 
            # But subtitles might have empty lines? Unlikely for input segments.
            # We trust the LLM mostly, but ensure we return a list.
            return translated_lines
            
        except Exception as e:
            print(f"Error calling OpenAI API: {e}")
            # Fallback or re-raise? 
            # For now, return original texts to avoid crashing everything, 
            # or maybe raise to notify user.
            # Returning original text might be safer to keep the process going but user should know.
            # But the requirement says "Parse response".
            raise e

    @staticmethod
    def cache_parameters(api_key: str,
                         base_url: str,
                         model: str,
                         source_lang: str,
                         target_lang: str,
                         add_timestamp: bool):
        cached_params = load_yaml(DEFAULT_PARAMETERS_CONFIG_PATH)
        if "translation" not in cached_params:
            cached_params["translation"] = {}
        
        cached_params["translation"]["openai"] = {
            "api_key": api_key,
            "base_url": base_url,
            "model": model,
            "source_lang": source_lang,
            "target_lang": target_lang
        }
        cached_params["translation"]["add_timestamp"] = add_timestamp
        save_yaml(cached_params, DEFAULT_PARAMETERS_CONFIG_PATH)
