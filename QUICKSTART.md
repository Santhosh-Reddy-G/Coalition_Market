# Quick Start Guide — Coalition Market

## Prerequisites
- Python 3.8+
- CUDA 11.8+ (for GPU training) or CPU-only setup
- Git

## Step 1: Get API Credentials (5 minutes)

### 1a. Hugging Face Token
- Go to https://huggingface.co/settings/tokens
- Click "New token" → select "Write" access
- Copy the token: `hf_xxxx...`

### 1b. OpenAI API Key
- Go to https://platform.openai.com/api-keys
- Click "Create new secret key"
- Copy the key: `sk-proj-xxxx...`

### 1c. Your HF Username
- Visit https://huggingface.co/settings/profile
- Copy your username (e.g., `Santhosh-14146`)

---

## Step 2: Configure Environment (1 minute)

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Edit `.env`:
```
HF_TOKEN=YOUR_HF_TOKEN_HERE
HF_USERNAME=Santhosh-14146
OPENAI_API_KEY=YOUR_HF_TOKEN_HERE
ENV_SPACE_URL=http://localhost:8000
```

**⚠️ IMPORTANT:** Add `.env` to `.gitignore` (already done) to never commit credentials.

---

## Step 3: Install Dependencies (5-10 minutes)

```bash
# Install core dependencies
pip install -r requirements.txt

# Install training dependencies
pip install unsloth trl peft accelerate bitsandbytes datasets matplotlib

# (Optional) For GPU support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**Verify installation:**
```bash
python setup.py
```

Expected output:
```
✓ .env file is valid
✓ All dependencies installed
✓ Environment server can start
✓ Notebook found
```

---

## Step 4: Start the Environment Server (Terminal 1)

```bash
# From project root
python -m uvicorn environment.server:app --reload --port 8000
```

You should see:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
```

**Verify it's running:**
```bash
curl http://localhost:8000/health
# Should return: {"status": "ok", ...}
```

---

## Step 5: Run the Training Notebook (Terminal 2)

```bash
# Navigate to project root
cd coalition_market

# Start Jupyter
jupyter notebook training/train.ipynb
```

**Then in the notebook:**
1. Cell 0 should load credentials from `.env` automatically ✓
2. Run Cell 1 (install dependencies) — this may take 5-10 minutes
3. Run Cell 2-28 in order (full training runs ~60 minutes on GPU)

**What each cell does:**
- **Cells 0-2**: Setup & login
- **Cells 3-5**: Collect baseline episodes (random policy)
- **Cells 6-10**: Load Qwen model with quantization
- **Cells 11-18**: Collect training data (rollouts)
- **Cells 19-22**: Run GRPO training
- **Cells 23-28**: Evaluate & save results

---

## Troubleshooting

### ❌ "Cannot reach environment at http://localhost:8000"
**Fix:** Make sure Terminal 1 is still running the server. Check with `curl http://localhost:8000/health`

### ❌ "HF_TOKEN not set or placeholder"
**Fix:** Edit `.env` and make sure you filled in the actual tokens (not the examples)

### ❌ "ImportError: No module named 'unsloth'"
**Fix:** Reinstall with `pip install --force-reinstall unsloth`

### ❌ "CUDA out of memory"
**Fix:** Reduce batch sizes in the notebook, or use CPU-only mode (slower but works)

---

## After Training

Once training completes, the notebook will:
1. ✅ Save a reward curve plot to `assets/reward_curve.png`
2. ✅ Upload the trained model to HuggingFace Hub at `Santhosh-14146/coalition-market-qwen2.5-grpo`
3. ✅ Print final metrics (baseline vs. trained performance)

---

## Next Steps (Optional)

### Deploy to HuggingFace Spaces (5-10 minutes)

Once you've verified training works locally:

1. Create a new Space on HF: https://huggingface.co/new-space
   - Name: `coalition-market-env`
   - SDK: `Docker`
   - License: MIT
   - Visibility: Public

2. Push your repo:
   ```bash
   git remote add hf https://huggingface.co/spaces/Santhosh-14146/coalition-market-env
   git push hf main
   ```

3. Update `.env` with the new Space URL:
   ```
   ENV_SPACE_URL=https://Santhosh-14146-coalition-market-env.hf.space
   ```

---

## Questions?

- Check the README.md for project details
- Review `environment/market_state.py` for game mechanics
- Check `training/train.ipynb` for training hyperparameters

Good luck! 🚀
