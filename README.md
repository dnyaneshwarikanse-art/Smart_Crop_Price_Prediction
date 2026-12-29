# Smart Crop Price Prediction System

## 1. Project Introduction
Smart Crop Price Prediction System is a Machine Learning-based project developed to predict onion modal prices using historical agricultural market data from Pune markets.

## 2. Project Objective
The main objective is to help farmers and agricultural stakeholders understand possible onion price trends using historical market data and machine learning techniques.

## 3. Dataset Description
The dataset contains historical onion market price information from Pune markets.

Important columns:
- Arrival_Date
- Market
- Commodity
- Min_Price
- Max_Price
- Modal_Price

## 4. Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- VS Code

## 5. Machine Learning Models
The following regression models were trained and compared:
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

**Best Performing Model:** Random Forest Regressor

## 6. Model Evaluation

Models were evaluated using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### Model Comparison Results

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Decision Tree | 209.05 | 458.10 | 0.7862 |
| Random Forest | 181.83 | 354.89 | 0.8717 |
| Gradient Boosting | 184.23 | 365.58 | 0.8639 |

The Random Forest Regressor achieved the best R² score of 0.8717 on the random test split.

**Note:** These results are based on a random train-test split. Performance on future unseen dates may differ.

## 7. Project Features
- Historical onion price data cleaning
- Feature engineering
- Machine learning model training
- Model comparison
- Feature importance analysis
- Onion price prediction
- Actual vs Predicted price visualization

## 8. Project Folder Structure

```text
Smart_Crop_Price_Prediction/
│
├── data/
├── src/
├── models/
├── reports/
├── README.md
└── requirements.txt
```

## 9. How to Run the Project

1. Install Python.
2. Open the project in VS Code.
3. Install the required libraries using:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the Python files inside the `src` folder in the required sequence.
5. Check the generated model files and graphs in the `models` and `reports` folders.

## 10. Conclusion

This project demonstrates how machine learning techniques can be used to analyze historical onion prices and estimate modal prices. The Random Forest Regressor performed best among the three evaluated models. Further improvements can be made using chronological validation and additional market data.

## Model Validation - Actual vs Predicted Prices

The graph below compares actual onion prices with predicted onion prices using the trained Random Forest model.

![Actual vs Predicted Onion Prices](reports/final_validation_graph.png)
## Model Performance

Best Model: Random Forest Regressor

| Evaluation Metric | Result |
|---|---:|
| MAE | 181.83 |
| RMSE | 354.89 |
| R² Score | 0.8717 |

The Random Forest model performed better than the Decision Tree and Gradient Boosting models on the test dataset.
