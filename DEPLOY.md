# Free ($0) Deployment Guide — DDCAR-Net Image Detector

## Option 1: Render Free Tier (Recommended — $0, No Credit Card, 512 MB RAM)

Because full PyTorch + `ddcar_net_best.pt` uses ~865 MB RAM, the project exports an **INT8 ONNX model** (`checkpoints/ddcar_net_int8.onnx`, **27.73 MB**) that runs via [onnx_inference.py](onnx_inference.py) + `onnxruntime` using only **~108 MB RAM** (safely inside Render's 512 MB Free limit) with **no PyTorch dependency**.

### Files Configured for Render
- [render.yaml](render.yaml) — Render Blueprint (`runtime: python`, `plan: free`, `PYTHON_VERSION: 3.12.8`, `healthCheckPath: /health`)
- [requirements-render.txt](requirements-render.txt) — `onnxruntime`, `numpy`, `pillow`
- [checkpoints/ddcar_net_int8.onnx](checkpoints/ddcar_net_int8.onnx) & [checkpoints/ddcar_net_int8.json](checkpoints/ddcar_net_int8.json) — un-ignored in [.gitignore](.gitignore) (27.73 MB, under GitHub's 100 MB limit so no Git LFS needed)

### Deploy Steps
1. Commit and push the deployment files to your GitHub repo (`https://github.com/abhaygupta-here/Research`):
   ```powershell
   git add .gitignore render.yaml requirements-render.txt web_app.py onnx_inference.py export_onnx.py web/ checkpoints/ddcar_net_int8.onnx checkpoints/ddcar_net_int8.json DEPLOY.md
   git commit -m "Add Render Free ONNX deployment"
   git push origin main
   ```
2. Go to [dashboard.render.com](https://dashboard.render.com) and sign in with GitHub (free, no credit card).
3. Click **New + → Blueprint** (or **New + → Web Service**):
   - Select your repo **`abhaygupta-here/Research`**.
   - If using **Blueprint**, Render automatically reads [render.yaml](render.yaml) and selects the **Free** plan.
   - If creating a **Web Service** manually:
     - **Runtime:** `Python 3`
     - **Build Command:** `pip install -r requirements-render.txt`
     - **Start Command:** `python web_app.py --onnx checkpoints/ddcar_net_int8.onnx --host 0.0.0.0 --port $PORT`
     - **Instance Type:** `Free` ($0/month)
     - **Environment Variable:** `PYTHON_VERSION` = `3.12.8`
     - **Health Check Path:** `/health`
4. Click **Deploy** — Render builds in ~30 seconds and publishes your live `https://<service-name>.onrender.com` URL.

*(Note: Render Free instances sleep after 15 minutes of inactivity and wake in ~30–60s on the next visit.)*

---

## Option 2: Hugging Face Spaces (Docker SDK — If `cpu-basic` Quota Is Enabled)
If your Hugging Face account has `cpu-basic` enabled (`https://huggingface.co/settings/account`), you can run the full PyTorch container via [Dockerfile](Dockerfile) + [deploy_space.py](deploy_space.py):
```powershell
hf auth login
python deploy_space.py --space <YOUR_USERNAME>/<SPACE_NAME>
```
