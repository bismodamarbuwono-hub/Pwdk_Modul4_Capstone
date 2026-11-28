# Food Detection & Calorie Estimator

YOLO11s model trained on the Calory dataset (12 Indonesian food classes). The app detects each dish in a photo,
counts them and estimates the total calories (one portion per detected item, values from the dataset labels).

## Run locally
```
pip install streamlit      # in the same environment where ultralytics/torch are installed
streamlit run app.py
```
`best.pt` must be in the same folder as `app.py`.

## Files
- `app.py` - Streamlit interface
- `calorie_utils.py` - kcal parsing and summary logic
- `best.pt` - trained weights
- `requirements.txt`, `packages.txt` - dependencies for Streamlit Community Cloud
