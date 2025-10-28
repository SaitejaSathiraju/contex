"""# main_translation.py
from flask import Flask, request, jsonify
import os
import logging
import time
from typing import Optional

# Try to import ollama if available (optional fallback)
try:
    import ollama
    OLLAMA_AVAILABLE = True
except Exception:
    OLLAMA_AVAILABLE = False

# Import MCP adapter from local file
from mcp_inference_adapter import default_adapter_from_env

app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Adapter and defaults
adapter = default_adapter_from_env()
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "gemma3:latest")
AGENT_TIMEOUTS = {
    'context': int(os.environ.get('AGENT_CONTEXT_TIMEOUT', '20')),
    'translate': int(os.environ.get('AGENT_TRANSLATE_TIMEOUT', '45')),
    'validate': int(os.environ.get('AGENT_VALIDATE_TIMEOUT', '15')),
    'qa': int(os.environ.get('AGENT_QA_TIMEOUT', '30')),
    'consistency': int(os.environ.get('AGENT_CONSISTENCY_TIMEOUT', '10')),
}

# Helper: generate via adapter or ollama fallback

def generate_text(prompt: str, model: str = DEFAULT_MODEL, timeout: Optional[int] = None) -> dict:
    """Generate text using MCP adapter; fallback to ollama if adapter fails and ollama available."""
    timeout = timeout or 30
    try:
        resp = adapter.generate(prompt=prompt, model=model, timeout=timeout)
        if resp.get('success'):
            return {'success': True, 'text': resp.get('response', ''), 'server': resp.get('server'), 'raw': resp.get('raw')}
        else:
            raise RuntimeError(resp.get('error', 'Adapter generation failed'))
    except Exception as e:
        logger.warning(f"Adapter generation failed: {e}")
        if OLLAMA_AVAILABLE:
            try:
                out = ollama.generate(model=model, prompt=prompt)
                return {'success': True, 'text': out.get('response', ''), 'server': 'ollama-local', 'raw': out}
            except Exception as e2:
                logger.error(f"Ollama fallback failed: {e2}")
                return {'success': False, 'error': str(e2)}
        return {'success': False, 'error': str(e)}

# Agent implementations
class ContextAgent:
    def analyze(self, text, source_lang, target_lang):
        prompt = f"Analyze the domain and legal context of the text. Respond JSON with domain, keyTerms, complexity, recommendations.\nText: {text}"
        result = generate_text(prompt, timeout=AGENT_TIMEOUTS['context'])
        if result.get('success'):
            return result['text']
        return None

class TranslationAgent:
    def translate(self, text, source_lang, target_lang, context_json=None, model=DEFAULT_MODEL):
        prompt = f"Translate the following text to {target_lang}. Provide ONLY the translation.\nContext: {context_json}\nText: {text}\nTranslation:" 
        result = generate_text(prompt, model=model, timeout=AGENT_TIMEOUTS['translate'])
        return result

class ValidationAgent:
    def validate(self, original_text, translated_text, source_lang, target_lang):
        prompt = f"Validate this translation for accuracy and completeness. Return JSON with status, accuracy, issues, recommendations.\nOriginal: {original_text}\nTranslation: {translated_text}"
        result = generate_text(prompt, timeout=AGENT_TIMEOUTS['validate'])
        return result

class QualityAgent:
    def improve(self, original_text, translated_text, source_lang, target_lang, context_json=None):
        prompt = f"Improve this translation for legal accuracy and formal tone. Provide only the improved translation.\nOriginal: {original_text}\nCurrent Translation: {translated_text}\nContext: {context_json}\nImproved:" 
        result = generate_text(prompt, timeout=AGENT_TIMEOUTS['qa'])
        return result

class LanguageConsistencyAgent:
    def check(self, text, target_lang, original_text=None):
        prompt = f"Check if the text uses only the target language {target_lang}. Return JSON with isConsistent, mixedWords, consistencyScore, recommendations.\nText: {text}"
        result = generate_text(prompt, timeout=AGENT_TIMEOUTS['consistency'])
        return result

# Multi-agent pipeline function

def agentic_translate(text, source_lang='auto', target_lang='te', model=DEFAULT_MODEL):
    metadata = {'start_time': time.time(), 'steps': {}}

    ctx_agent = ContextAgent()
    trans_agent = TranslationAgent()
    val_agent = ValidationAgent()
    cons_agent = LanguageConsistencyAgent()
    qa_agent = QualityAgent()

    # 1. Context analysis
    metadata['steps']['context'] = {'status': 'running'}
    try:
        context = ctx_agent.analyze(text, source_lang, target_lang)
        metadata['steps']['context'].update({'status': 'completed', 'result': context})
    except Exception as e:
        metadata['steps']['context'].update({'status': 'error', 'error': str(e)})
        context = None

    # 2. Primary translation
    metadata['steps']['translation'] = {'status': 'running'}
    trans_resp = trans_agent.translate(text, source_lang, target_lang, context, model=model)
    if not trans_resp.get('success'):
        metadata['steps']['translation'].update({'status': 'error', 'error': trans_resp.get('error')})
        return {'success': False, 'error': 'Translation failed', 'metadata': metadata}

    primary_translation = trans_resp['text']
    metadata['steps']['translation'].update({'status': 'completed', 'result_preview': primary_translation[:200]})

    # 3. Validation
    metadata['steps']['validation'] = {'status': 'running'}
    val_resp = val_agent.validate(text, primary_translation, source_lang, target_lang)
    metadata['steps']['validation'].update({'status': 'completed', 'raw': val_resp})

    # 4. Consistency
    metadata['steps']['consistency'] = {'status': 'running'}
    cons_resp = cons_agent.check(primary_translation, target_lang, original_text=text)
    metadata['steps']['consistency'].update({'status': 'completed', 'raw': cons_resp})

    # 5. Quality improvement if validation suggests revision or consistency low
    needs_revision = False
    try:
        # simple heuristics: look for keywords in validation response
        if isinstance(val_resp, dict) and val_resp.get('success') is False:
            needs_revision = True
        else:
            # naive check in text
            vr = val_resp.get('text') if isinstance(val_resp, dict) else (val_resp or '')
            if 'needs_revision' in (vr or '').lower() or 'invalid' in (vr or '').lower():
                needs_revision = True
    except Exception:
        needs_revision = True

    final_translation = primary_translation
    metadata['steps']['quality'] = {'applied': False}

    if needs_revision:
        metadata['steps']['quality']['applied'] = True
        qa_resp = qa_agent.improve(text, primary_translation, source_lang, target_lang, context)
        if qa_resp.get('success'):
            final_translation = qa_resp['text']
            metadata['steps']['quality'].update({'result_preview': final_translation[:200]})
        else:
            metadata['steps']['quality'].update({'error': qa_resp.get('error')})

    metadata['end_time'] = time.time()
    metadata['duration'] = metadata['end_time'] - metadata['start_time']

    return {'success': True, 'translation': final_translation, 'original': text, 'metadata': metadata}

# Flask routes

@app.route('/')
def index():
    return jsonify({'service': 'Indic Translation Agentic Engine', 'status': 'ready'})

@app.route('/api/translate-text', methods=['POST'])
def api_translate_text():
    data = request.get_json() or {}
    text = data.get('text')
    target_lang = data.get('target_language', 'te')
    source_lang = data.get('source_language', 'auto')
    model = data.get('model', DEFAULT_MODEL)

    if not text:
        return jsonify({'success': False, 'error': 'No text provided'}), 400

    result = agentic_translate(text, source_lang=source_lang, target_lang=target_lang, model=model)
    return jsonify(result)

@app.route('/api/multi-agent-translate', methods=['POST'])
def api_multi_agent_translate():
    # For backward compatibility with earlier UI
    return api_translate_text()

@app.route('/api/status')
def status():
    return jsonify({'success': True, 'adapter_servers': [s.get('name') for s in adapter.servers], 'ollama_available': OLLAMA_AVAILABLE})

@app.route('/api/debug', methods=['GET'])
def api_debug():
    return jsonify({'adapter_config': adapter.servers, 'default_model': DEFAULT_MODEL, 'timeouts': AGENT_TIMEOUTS})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    logger.info(f"Starting translation-only agentic server on port {port}")
    app.run(host='0.0.0.0', port=port)
"""