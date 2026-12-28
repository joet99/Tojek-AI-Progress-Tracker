# 🤖 OpenAI's 5 Levels of AI — Daily Progress Tracker

A live, daily-updated executive dashboard tracking real-world AI milestones against **OpenAI's 5 Levels of AI Roadmap** (from Chatbots to Organizations).

> **🔗 Live Dashboard:** `https://<your-username>.github.io/ai-progress-tracker/`  
> **📚 Curated Research Base:** [AI Progress Tracker (NotebookLM)](https://gemini.google.com/notebook/5ebafb8e-2914-4650-a21e-ef7109d09242)

## The 5 Levels at a Glance

| Level | Stage | What It Means |
| :--- | :--- | :--- |
| **1** | **Chatbots** | AI with conversational language capabilities for answering questions and generating content. |
| **2** | **Reasoners** | Human-level problem-solving models that handle complex, multi-step logic without external tools. |
| **3** | **Agents** | Autonomous systems that can plan, use tools, and take real-world actions over time. |
| **4** | **Innovators** | AI capable of aiding in original invention and generating novel scientific or creative breakthroughs. |
| **5** | **Organizations** | Coordinated AI systems capable of executing the end-to-end work of an entire organization. |

## How It Works

1. **Automated Daily Synthesis:** A scheduled GitHub Action runs `scripts/update_tracker.py` daily at 8:00 AM CST using **Gemini 1.5 Flash** with Google Search grounding to identify verified AI milestones from the past 24 hours.
2. **Structured Data Layer:** Updates are written directly to `data.json`, keeping maturity scores, status tags, and the daily evidence log cleanly separated from the UI.
3. **Zero-Maintenance Hosting:** `index.html` fetches `data.json` dynamically on load and serves via **GitHub Pages**—so every automated commit immediately refreshes the live dashboard.

---
*Curated and maintained as part of ongoing research into enterprise AI adoption and agentic automation.*
