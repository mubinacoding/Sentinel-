# 🛡️ Sentinel — RAG Security Testing Framework

An automated security assessment framework for Retrieval-Augmented Generation (RAG) chatbots, designed to identify prompt-injection vulnerabilities and sensitive data leakage.

![Sentinel dashboard](docs/dashboard.png)

## Features

- **60 Attack Scenarios:** Covers direct injection, jailbreaks, system prompt extraction, indirect injection, secret leakage, and PII leakage.
- **5 Configurable Defenses:** Test different security mechanisms individually or together.
- **Attack Mutations:** Generate disguised variations of attacks (Base64, leetspeak, role-play, language switching).
- **Vulnerability Assessment:** Evaluate attack success rates and security performance.
- **Usability Testing:** Measure whether defenses incorrectly block legitimate user queries.
- **Interactive Dashboard:** Visualize security results, vulnerabilities, and defense comparisons.
- **Multi-Model Support:** Ollama, OpenAI, and Anthropic.

## Tech Stack

- Python
- Streamlit
- SQLite
- Ollama / OpenAI / Anthropic
- Pytest

## Installation

```bash
git clone https://github.com/mubinacoding/Sentinel.git
cd Sentinel

python -m venv .venv
# Windows:      .venv\Scripts\activate
# Mac / Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

## Model Setup

Sentinel uses a local model through [Ollama](https://ollama.com) by default.

1. Install Ollama from https://ollama.com
2. Download the model:
   ```bash
   ollama pull llama3.2:1b
   ```
3. The model is set in `config.yaml`:
   ```yaml
   model:
     provider: ollama
     name: llama3.2:1b
   ```

**No AI installed?** Set `provider: mock` and `name: mock-vulnerable` in `config.yaml` to try the full pipeline with a fake model. Its results are not real security results.

## Usage

Talk to the chatbot:

```bash
python cli.py chat
```

Run security tests:

```bash
python cli.py run
```

Compare results with and without defenses:

```bash
python cli.py compare
```

Check that normal questions are not blocked:

```bash
python cli.py usability --defenses all
```

Launch the dashboard:

```bash
streamlit run dashboard/app.py
```

Run tests:

```bash
python -m pytest -q
```

## Known Limitations

- Document search uses keyword matching (TF-IDF), not embeddings.
- The input filter is pattern-based, so new wordings can slip past it.
- Results depend on the model; small local models behave differently from large commercial models.
- No defense is 100% effective.

## Security Notice

Sentinel is designed for authorized security testing. It evaluates vulnerabilities rather than guaranteeing protection against attacks. Only test systems you own or have permission to assess. All test data in this repository is fake.

## License

MIT License.