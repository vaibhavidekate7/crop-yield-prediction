# CropYield – Streamlit App

A Streamlit interface for the crop-yield Linear Regression project.

## Files
- `app.py`: Streamlit application and model pipeline.
- `yield_df.csv`: dataset used by the application.
- `requirements.txt`: Python dependencies.

## Run locally
1. Install Python.
2. Open a terminal in this folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the application:

   ```bash
   streamlit run app.py
   ```

## Deploy
Push these files to a GitHub repository. On Streamlit Community Cloud, create an app from that repository and choose `app.py` as the main file.

## Notes
The app trains the Linear Regression model when it starts and caches it for the session. The exported `Unnamed: 0` index column is excluded because it is not a meaningful prediction feature. Model metrics may therefore differ from the original notebook.
