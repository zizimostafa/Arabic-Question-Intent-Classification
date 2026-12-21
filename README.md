# Arabic Question Intent Classification — ML2 Project 6

## Academic project
Pretrained Qwen2.5-14B-Instruct, 4-bit NF4, zero-shot and fixed few-shot prompting, explicit rules, and constrained A–N scoring across 14 intent classes. No model training, no retrieval. AAFAQ: 5,009 original rows, 4,608 cleaned, 2,000 selected; pool 1,000, validation 500, test 500. Best validation method: few5_rules (80.60%). Final test: 79.40% accuracy, 76.72% Macro F1, 80.05% weighted F1, 90.40% Top-2 accuracy (not Top-1).

Team: Sarah Hassan Mostafa, Zizi Mostafa Alassal, Sara Mohamed Abdelhakam.
Teaching Assistant: Sarah Ahmed. Instructor: Dr. Badria Dahy.

## Run the experiment
Open notebooks/qwen2-5-14b-instruct.ipynb in Kaggle or Colab with a GPU and Internet, add the AAFAQ CSV, and run. The submitted notebook includes the original saved outputs. The dataset is not bundled; obtain it from its original source.

## Live Streamlit demo (temporary GPU backend)
1. Download model_config.json from the final 14B notebook's Final_Artifacts folder.
2. Upload that JSON as a Kaggle input and open notebooks/Run_GPU_Backend.ipynb in Kaggle. Enable GPU and Internet. Run all four code cells. The model is not retrained and the test is not repeated.
3. Keep the session running. Copy the temporary HTTPS Gradio share URL. Verify the backend by entering a question in Gradio.
4. Deploy app.py from this repository on https://share.streamlit.io. In Advanced settings → Secrets, add:
   `backend_url = "https://YOUR-NEW-LINK.gradio.live"`
5. The public Streamlit site is the frontend; inference runs on the temporary Kaggle GPU. Update the secret whenever the backend URL changes. If the Kaggle session stops, classification will not work. Do not send sensitive input into a public demo.

The app was statically checked but has not been deployed or live tested. A permanent demo requires a persistent GPU backend.
