# Hosting AgentWeave for free

Three ways, easiest first. The app is a normal FastAPI server, so any Python/Docker
host works. It runs fully on the offline grounded model, so **no API keys are needed**.

---

## Option 1 — Instant public URL (no account, 30 seconds) ⚡
Best for showing it live in the demo. The URL is temporary (lives while your PC + the
tunnel run) and needs no signup.

1. Double-click **`run.bat`** — starts the server on http://localhost:8017
2. Double-click **`tunnel.bat`** — prints a public URL like `https://xxxxxx.lhr.life`
3. Share/open that URL from any device.

Uses the built-in Windows `ssh` + the free [localhost.run](https://localhost.run) service.
Keep both windows open during the demo. Close them to take it offline.

---

## Option 2 — Hugging Face Spaces (permanent, free, no credit card) ⭐ recommended
Gives a permanent URL like `https://<you>-agentweave.hf.space`.

1. Create a free account at https://huggingface.co
2. **New → Space** → choose **Docker** (blank) → name it `agentweave`.
3. Upload all files from this folder (drag-drop in the Space's *Files* tab, or `git push`
   to the Space repo).
4. Edit the Space's **`README.md`** so it starts with this exact block (tells HF how to run):

   ```
   ---
   title: AgentWeave
   emoji: 🕸️
   colorFrom: indigo
   colorTo: blue
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```

5. The Space builds from the included **`Dockerfile`** and goes live automatically.
   (Free Spaces sleep when idle and wake on the next visit.)

---

## Option 3 — Render (permanent, free web service)
Gives a URL like `https://agentweave.onrender.com`.

1. Push this folder to a GitHub repo.
2. Create a free account at https://render.com
3. **New + → Blueprint** → connect the repo. Render reads the included **`render.yaml`**
   and deploys. (Free instances spin down when idle and cold-start on the next request.)

---

### Using a real LLM on the hosted site (optional)
Everything works offline. To enable real free-form reasoning, set an environment
variable on the host and pick the matching provider in the top-right dropdown:
- `GROQ_API_KEY` (free at https://console.groq.com) → choose **Groq**
- `OPENAI_API_KEY` → choose **OpenAI**

### Notes
- The slim `requirements.txt` is used for hosting (no torch) so free builds succeed.
  `requirements-full.txt` adds MiniLM/BLIP for local use only.
- Uploaded files are ephemeral on free hosts (wiped on restart) — fine for a demo.
