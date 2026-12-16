# Third-party notices

RAG Quality Studio is an independent downstream portfolio project. It **uses** the following open-source packages rather than copying or claiming ownership of their source code.

- **DeepEval 4.3.7** — https://github.com/confident-ai/deepeval — Apache License 2.0. Used as the evaluation framework: native RAG metrics (Faithfulness, Answer Relevancy, Contextual Precision, Contextual Recall), metric/LLMTestCase contracts and base model interface. This repository adds its own knowledge base, evaluation dataset, DeepSeek adapter for the live `deepseek-flash` model id, deterministic rule metrics, orchestration, gate and reports. See upstream LICENSE for full terms and notices.
- Python dependencies (openai, requests, python-dotenv, rank-bm25, jieba, openpyxl, pytest and transitive dependencies) retain their respective licenses. See installed package metadata for details.
- DeepSeek model/API is a third-party service; its availability, pricing and terms are governed by its provider. API keys are never committed.
- All knowledge-base documents and evaluation questions in this repository are synthetic demonstration data for the fictional company “星云科技”, not real company policies or personal data.
