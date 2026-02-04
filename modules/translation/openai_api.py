import requests
import os
import gradio as gr
from typing import List
import json

from modules.utils.paths import (
    TRANSLATION_OUTPUT_DIR,
    DEFAULT_PARAMETERS_CONFIG_PATH,
    I18N_YAML_PATH,
)
from modules.utils.subtitle_manager import get_writer, generate_file
from modules.utils.files_manager import load_yaml, save_yaml


class OpenAIAPI:
    def __init__(self, output_dir: str = TRANSLATION_OUTPUT_DIR):
        self.output_dir = output_dir
        self.max_batch_size = 50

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
            "Italian": "IT",
        }

    @property
    def available_target_langs(self):
        return self.available_source_langs

    def translate_openai(
        self,
        api_key: str,
        base_url: str,
        model: str,
        fileobjs: list,
        source_lang: str,
        target_lang: str,
        is_bilingual: bool = False,
        add_timestamp: bool = True,
        progress=gr.Progress(),
    ) -> list:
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
            is_bilingual=is_bilingual,
            add_timestamp=add_timestamp,
        )

        files_info = {}
        for file_path in fileobjs:
            file_name, file_ext = os.path.splitext(os.path.basename(file_path))
            writer = get_writer(file_ext, self.output_dir)
            segments = writer.to_segments(file_path)

            batch_size = self.max_batch_size
            context_history = []  # To store last few translations for context

            for batch_start in range(0, len(segments), batch_size):
                progress(batch_start / len(segments), desc="Translating...")
                batch_segments = segments[batch_start : batch_start + batch_size]

                # Prepare structured JSON input
                batch_input = [
                    {"id": i, "text": seg.text} for i, seg in enumerate(batch_segments)
                ]

                translated_map = self.request_openai_translate(
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    batch_input=batch_input,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    context_history=context_history,
                )

                # Update segments and build context for next batch
                current_batch_context = []
                for i, seg in enumerate(batch_segments):
                    translated_text = translated_map.get(i, seg.text)
                    original_text = seg.text

                    if is_bilingual:
                        seg.text = f"{original_text}\n{translated_text}"
                    else:
                        seg.text = translated_text

                    current_batch_context.append(
                        {"src": original_text, "tr": translated_text}
                    )

                # Keep last 5 lines for sliding window context
                context_history = current_batch_context[-5:]

            subtitle, output_path = generate_file(
                output_dir=self.output_dir,
                output_file_name=file_name,
                output_format=file_ext,
                result=segments,
                add_timestamp=add_timestamp,
            )

            files_info[file_name] = {"subtitle": subtitle, "path": output_path}

        total_result = ""
        for file_name, info in files_info.items():
            total_result += "------------------------------------\n"
            total_result += f"{file_name}\n\n"
            total_result += f"{info['subtitle']}"
        gr_str = (
            f"Done! Subtitle is in the outputs/translation folder.\n\n{total_result}"
        )

        output_file_paths = [item["path"] for key, item in files_info.items()]
        return [gr_str, output_file_paths]

    def request_openai_translate(
        self,
        api_key: str,
        base_url: str,
        model: str,
        batch_input: List[dict],
        source_lang: str,
        target_lang: str,
        context_history: List[dict] = None,
    ) -> dict:
        """Request API response from OpenAI or compatible server using JSON and Context Window"""

        context_str = ""
        if context_history:
            context_str = "\nContext from previous lines for consistency:\n"
            for item in context_history:
                context_str += f"Original: {item['src']} -> Translated: {item['tr']}\n"

        system_prompt = (
            f"You are a professional subtitle translator. Translate from {source_lang} to {target_lang}.\n"
            f"{context_str}\n"
            "Instructions:\n"
            "1. Return the result strictly as a JSON object with a 'translations' key containing an array.\n"
            "2. Each item in the array must have 'id' (matching the input) and 'tr' (translated text).\n"
            "3. Do not merge, split, or skip any lines. Every input ID must have exactly one translation.\n"
            "4. Maintain consistent terminology and tone based on the provided context.\n"
            "5. Only provide the JSON object, no other explanations."
        )

        user_content = json.dumps(batch_input, ensure_ascii=False)

        if not base_url.endswith("/"):
            base_url += "/"

        endpoint = "chat/completions"
        if base_url.endswith("chat/completions"):
            url = base_url
        else:
            url = f"{base_url.rstrip('/')}/{endpoint}"

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }

        try:
            response = requests.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

            content = data["choices"][0]["message"]["content"].strip()

            # Handle potential markdown wrapper if LLM ignores system prompt
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.split("```")[0].strip()

            translated_data = json.loads(content)
            result_map = {
                item["id"]: item["tr"]
                for item in translated_data.get("translations", [])
            }
            return result_map

        except Exception as e:
            print(f"Error calling OpenAI API: {e}")
            # Return empty map on error to allow the loop to continue with defaults
            return {}

    @staticmethod
    def cache_parameters(
        api_key: str,
        base_url: str,
        model: str,
        source_lang: str,
        target_lang: str,
        is_bilingual: bool,
        add_timestamp: bool,
    ):
        cached_params = load_yaml(DEFAULT_PARAMETERS_CONFIG_PATH)
        if "translation" not in cached_params:
            cached_params["translation"] = {}

        cached_params["translation"]["openai"] = {
            "api_key": api_key,
            "base_url": base_url,
            "model": model,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "is_bilingual": is_bilingual,
        }
        cached_params["translation"]["add_timestamp"] = add_timestamp
        save_yaml(cached_params, DEFAULT_PARAMETERS_CONFIG_PATH)
