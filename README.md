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

## Results (test split, all 12 foods)

Final model: YOLO11s, image size 640, trained with geometric augmentation
(fliplr 0.5, translate 0.1, scale 0.5, mosaic 1.0) plus HSV colour jitter.

| Metric | Test |
|---|---|
| mAP@0.5 | 0.840 |
| mAP@0.5:0.95 | 0.560 |
| Precision | 0.824 |
| Recall | 0.843 |

Calorie error per image (test, confidence 0.30, chosen on valid):
WAPE 21.8%, MAE 46 kcal, bias -7 kcal.

### Experiments (valid split)

| Run | mAP@0.5 | mAP@0.5:0.95 | P | R |
|---|---|---|---|---|
| s_640_geo (final) | 0.902 | 0.621 | 0.851 | 0.853 |
| m_640_geo | 0.869 | 0.599 | 0.799 | 0.760 |
| s_800_geo | 0.865 | 0.586 | 0.829 | 0.778 |

The final model was picked on valid and measured once on test.

### Limitations
- mAP@0.5 and recall are above 80%, but mAP@0.5:0.95 is 0.56, below the 80% target.
- Rare classes (e.g. Sayur sop) have very few test boxes, so their scores are noisy.
- Every detection counts as one fixed portion, so the calorie value is an estimate.

Streamlit Link: https://mkioz5b2wkcncypfep5uga.streamlit.app/
