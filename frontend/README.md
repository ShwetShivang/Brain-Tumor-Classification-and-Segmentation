# NeuroLens AI Workstation

From the repository root, install Python dependencies and start FastAPI.

```powershell
python -m pip install -r requirements.txt
uvicorn app.api_server:app --reload --port 8000
```

In another terminal, run Vite.

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL printed in the terminal. The development server proxies requests to FastAPI. For a production build, run `npm run build` from this directory, restart FastAPI, and open http://127.0.0.1:8000/.

- Clinical XAI accepts JPEG and PNG. The image guard runs before inference artifacts are created. The CNN produces scores and Grad-CAM. ViT scores and attention require the trained ViT checkpoint. Segmentation requires the trained U-Net checkpoint. Dice and IoU require a matched reference mask.
- Robustness & Domain compares scores after a bounded brightness change. The paired-image CLI in the YAML workspace evaluates precomputed perturbations.
- Generative Studio browses and plays saved training artifacts from `results/phase5/{diffusion,gan,vae}`. Runtime reverse diffusion requires model and trajectory artifacts that are absent from this checkout.
- Without the CNN checkpoint the interface opens in demo mode and returns an availability error for inference requests. Streamlit remains available through `python -m streamlit run app/streamlit_app.py`.
