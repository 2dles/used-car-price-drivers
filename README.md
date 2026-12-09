# What Drives the Price of a Used Car?

Practical Application II for the UC Berkeley Professional Certificate in Machine Learning & Artificial Intelligence.

**Notebook:** [used_car_price_analysis.ipynb](used_car_price_analysis.ipynb)

## Business Problem

A used car dealership wants to know what consumers value in a used car so it can fine-tune its inventory. I reframed this as a regression problem: predict listing price from a car's attributes, then use the model's coefficients to see which attributes raise or lower price while holding the others constant.

## Data

426,880 used car listings from Kaggle (`data/vehicles.csv.gz`), including price, year, manufacturer, condition, cylinders, fuel, odometer, title status, transmission, drive, body type, paint color and state.

**Cleaning:** removed duplicate reposts, kept prices between $1K and $100K, years 1990 to 2022 and mileage up to 400K, dropped mostly-empty or overly granular columns (`size`, `model`, `region`, `VIN`), and filled remaining missing categories with `unknown`. About 212K listings remained. Price was log-transformed because it is heavily right-skewed.

## Approach

Following CRISP-DM, I compared four models on an 80/20 train/test split, tuning each with 5-fold cross-validation and `GridSearchCV`:

| Model | Test R² (log price) | Test RMSE | Test MAE |
|---|---|---|---|
| Baseline (always predict the mean) | 0.00 | $13,901 | $9,434 |
| Linear Regression | 0.73 | $7,242 | $4,299 |
| **Ridge** (alpha = 10, cubic age/mileage terms) | **0.75** | **$7,138** | **$4,187** |
| Lasso (alpha = 0.0001) | 0.73 | $7,236 | $4,294 |

RMSE and MAE are reported in dollars so they're easy to interpret. RMSE penalizes big misses on expensive cars more heavily, and MAE is the typical error on a single car.

## Key Findings

Effects below come from the interpretable Ridge model and hold all other features constant.

- **Age and mileage drive value.** Each extra year takes about 6.6% off the price, and each extra 10,000 miles about 3.8%.
- **Diesel, 4WD and trucks earn premiums.** Diesel is about +82% (gas -11%), 4WD +15% (FWD -13%), and pickups (+15%) and trucks (+13%) beat sedans (-18%) and hatchbacks (-19%).
- **Condition matters.** Excellent, like-new and new cars list about +22%, while fair condition is about -35%.
- **Clean titles sell for more.** Clean titles are about +19%; salvage (-12%), rebuilt (-5%) and missing titles (-32%) sell for less.
- **Engine size and brand.** 8-cylinder engines add about 14%, 4-cylinders subtract about 21%. Tesla, Porsche, Lexus and Land Rover hold value best; Fiat, Mercury, Saturn and Mitsubishi the least.

## Recommendations for the Dealership

1. **Prioritize late-model trucks, 4WD vehicles and diesels with clean titles.** Diesels list about 82% above the average car and 4WD about 15% above (front-wheel drive is 13% below). Pickups (+15%) and trucks (+13%) beat sedans (-18%) even after accounting for age and mileage.
2. **Avoid salvage, rebuilt and missing-title cars, or buy them at a deep discount.** Clean titles carry about a 19% premium; missing titles sell about 32% below average and salvage 12% below.
3. **Invest in reconditioning when it can lift a car's condition grade.** Going from fair (-35%) to excellent (+22%) is a swing of roughly 57 points, the largest effect a dealer can directly change.
4. **Price off age and mileage first.** Each extra year cuts price by about 6.6% and each extra 10,000 miles by about 3.8%. Set the base price from these, then adjust for drivetrain, fuel, body type and condition.

## Next Steps

- Add trim level, options and accident history (for example from VIN decoding) to improve predictions.
- Track days on lot to find inventory that sells fastest.
- Retrain regularly, since used car prices shifted sharply in 2021 and 2022.

## Repository Structure

```
├── README.md
├── used_car_price_analysis.ipynb   # full CRISP-DM analysis
└── data/
    └── vehicles.csv.gz             # Kaggle used car listings (compressed)
```
