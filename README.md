# Used Car Price Prediction and Market Segmentation

Predicting the price of second-hand cars and finding natural market segments in 50,000 UK sales records, using seven regression models, a tuned neural network and four clustering algorithms.

**Tools:** Python, pandas, NumPy, scikit-learn, TensorFlow/Keras, Matplotlib, Seaborn
**Context:** MSc Artificial Intelligence and Data Science, University of Hull (Artificial Intelligence and Machine Learning module, 2026)

## Key results

| Model (test set, 9,998 cars) | R² | RMSE | MAE |
|---|---|---|---|
| **Neural network (numeric + categorical)** | **0.99994** | **£131** | **£74** |
| Random forest (numeric + categorical) | 0.99799 | £738 | £332 |
| Polynomial (degree 3), 3 numeric features | 0.93335 | £4,248 | £2,331 |
| Linear, year of manufacture only | 0.51639 | £11,442 | £7,016 |

- Year of manufacture is the strongest single predictor (r = 0.71 with price), mileage the strongest negative one (r = −0.63).
- Adding manufacturer, model and fuel type lifts a random forest from R² 0.93 to 0.998, so the categorical variables carry most of the remaining signal.
- The clearest market split is **engine size + price at k = 2**: 43,709 standard cars (mean £9,997) and 6,279 premium cars (mean £40,504). Ward agglomerative clustering separated them best (silhouette 0.687).

![Model comparison](images/fig6_model_comparison.png)
![Clusters](images/fig10_cluster_scatter.png)

## What the notebook does

1. **Cleaning:** loads 50,000 rows, removes 12 exact duplicates and checks for impossible values, leaving 49,988 cars.
2. **Single-feature regression:** linear vs polynomial (degree 2 to 5) on engine size, year and mileage, scored on R², RMSE, MAE and 5-fold cross-validation.
3. **Multi-feature regression:** combinations of numerical features with linear and polynomial models.
4. **Categorical features:** one-hot encoding with a linear model and random forests, plus feature importance.
5. **Neural network:** a Keras MLP tuned in four stages (architecture, learning rate, dropout, batch size) on a separate validation set, with early stopping. Final network: 256-128-64, 48,129 weights.
6. **Model comparison:** every model refitted and scored on the same held-out test set.
7. **Clustering:** k-means across 11 feature combinations (elbow, silhouette, Davies-Bouldin), then compared with Ward agglomerative, Gaussian mixture and DBSCAN.

## Project structure

```
car_price_prediction_and_segmentation.ipynb   full analysis with outputs
images/                                       figures produced by the notebook
requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook car_price_prediction_and_segmentation.ipynb
```

The dataset (`car_sales_data.csv`, a mock second-hand car sales dataset) was supplied by the university for the module and isn't included here. Place it next to the notebook to re-run it.

## Author

Shisham Bhattarai, MSc AI and Data Science, University of Hull
