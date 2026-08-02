# J.A.R.V.I.S — AI Assistant for Linux

> **Just A Rather Very Intelligent System**  
> A modular, production-quality AI assistant built in Python — designed to evolve into a full Iron Man-style desktop AI.

---

## Features (Phase 1)

- Modular architecture — every component is independent and swappable
- Supports 4 LLM providers: **Ollama** (local), **Gemini**, **OpenAI**, **Claude**
- Streaming responses printed token by token
- Persistent conversation memory (JSON)
- Structured logging with log rotation
- Rich CLI with input history and autocomplete
- Full type hints and async design
- Zero hardcoded secrets — all config via `.env`

---

## Project Structure

```
jarvis/
├── app.py                  # Entry point & CLI loop
├── config.py               # All settings (pydantic-settings)
├── requirements.txt
├── .env                    # Your config (never commit this)
├── .env.example            # Template for new installs
│
├── core/
│   ├── assistant.py        # Main orchestrator
│   ├── memory.py           # Conversation history manager
│   ├── logger.py           # Logging system (loguru)
│   ├── tools.py            # Tool registry
│   └── settings.py         # Runtime settings accessor
│
├── llm/
│   ├── base.py             # Abstract provider interface
│   ├── ollama.py           # Ollama (local models)
│   ├── gemini.py           # Google Gemini
│   ├── openai.py           # OpenAI GPT
│   └── claude.py           # Anthropic Claude
│
├── voice/                  # Phase 3: STT / TTS
├── tools/                  # Phase 2: file, terminal, launcher
├── memory/                 # conversation.json saved here
├── logs/                   # jarvis.log saved here
└── utils/
    └── helpers.py          # Shared utility functions
```

---

## Quick Start

### 1. Clone / set up the project

```bash
mkdir ~/jarvis && cd ~/jarvis
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
nano .env   # Set your provider and API keys
```

### 3. Run (Ollama — no API key needed)

```bash
# Pull a model first
ollama pull qwen2.5:0.5b

# Start JARVIS
python app.py
```

---

## Choosing a Provider

| Provider | Speed | Cost | Requires |
|----------|-------|------|----------|
| `ollama` | Depends on hardware | Free | Ollama installed |
| `gemini` | Fast | Free tier available | `GEMINI_API_KEY` |
| `openai` | Fast | Paid | `OPENAI_API_KEY` |
| `claude` | Fast | Paid | `CLAUDE_API_KEY` |

Switch provider at runtime:
```bash
python app.py --provider gemini
python app.py --provider ollama --model qwen2.5:1.5b
```

---

## Recommended Local Models (Ollama)

These are optimised for the hardware profile of this project (i5 CPU, 6GB RAM):

| Model | Size | Best for |
|-------|------|----------|
| `qwen2.5:0.5b` | 397MB | Fastest responses |
| `qwen2.5:1.5b` | 986MB | Balanced quality/speed |
| `deepseek-r1:1.5b` | 1.1GB | Reasoning tasks |
| `gemma2:2b` | 1.6GB | Strong general use |
| `llama3.2:3b` | 2.0GB | Best quality |

---

## CLI Commands

| Command | Action |
|---------|--------|
| `exit` / `quit` | Shut down JARVIS |
| `clear` | Wipe conversation memory |
| `status` | Show runtime info |
| ↑ Arrow key | Browse input history |

---

## CLI Flags

```bash
python app.py --help
python app.py --debug                            # Enable DEBUG logs
python app.py --provider ollama                  # Override provider
python app.py --provider ollama --model gemma2:2b  # Override model
```

---

## Configuration Reference

All settings live in `.env`. Key options:

```env
LLM_PROVIDER=ollama          # ollama | gemini | openai | claude
OLLAMA_MODEL=qwen2.5:0.5b    # Model name
TEMPERATURE=0.7              # 0.0 (focused) → 2.0 (creative)
MAX_TOKENS=2048              # Max response length
MEMORY_ENABLED=true          # Keep conversation context
MEMORY_MAX_TURNS=20          # How many turns to remember
STREAM_RESPONSES=true        # Print tokens as they arrive
LOG_LEVEL=INFO               # DEBUG | INFO | WARNING | ERROR
```

---

## Roadmap

### Phase 2 — Tools & Actions
- [ ] Terminal execution (`tools/terminal.py`)
- [ ] File manager (`tools/file_manager.py`)
- [ ] App launcher (`tools/app_launcher.py`)
- [ ] Document writer (`tools/document_writer.py`)
- [ ] Intent classifier (auto-select tools from user message)

### Phase 3 — Voice
- [ ] Speech-to-text (`voice/speech_to_text.py`)
- [ ] Text-to-speech (`voice/text_to_speech.py`)
- [ ] Wake word detection

### Phase 4 — Intelligence
- [ ] Vector memory (semantic search over past conversations)
- [ ] Web search tool
- [ ] System monitoring (CPU, RAM, disk)
- [ ] Multi-agent support

### Phase 5 — GUI
- [ ] Desktop GUI (CustomTkinter or PyQt6)
- [ ] System tray integration
- [ ] Screen vision

---

## Built By

**Arthur Frank** ([@Phinomenol](https://github.com/PHINOMENOL))  
Arusha Technical College — Tanzania  

---

*JARVIS is a personal project inspired by Iron Man's AI assistant.  
Built with Python, Ollama, and a lot of ambition.*
