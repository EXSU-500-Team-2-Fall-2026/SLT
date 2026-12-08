# Deployment

The public demo at https://slt-skin-lesion-triage.onrender.com is a Render web service on the free plan, built from the `Dockerfile` in this folder. The Dockerfile clones this repository's `main` branch, installs CPU-only PyTorch and the pinned requirements, and starts `python -m src.interface`, which listens on the port given in `PORT`.

Render settings: language Docker, branch `main`, Dockerfile path `deploy/huggingface/Dockerfile`, Free instance. Render rebuilds the service after each push to `main`.

The folder name comes from a first plan to host on Hugging Face Spaces, which no longer offers free Docker hosting. It was kept so the Render settings did not have to change.

**Research use only. Not a medical device.** Use de-identified dermoscopic images only. Do not use the results to diagnose a lesion or guide referral, biopsy, or treatment.
