# House Price Prediction

This sample predicts house prices with gradient boosting and lets a hyperparameter search choose the learning rate.
Everything goes through `AiModelBuilder`.

## What You'll Learn

- How to give the builder a search space and a search method
- How to evaluate the winning model on rows it has never seen
- How to read R2, MAE and RMSE

## The Data

The sample generates 600 houses with five features: square footage, bedrooms, bathrooms, age and a location score. It
trains on 500 of them and keeps 100 for the final evaluation.

## Hyperparameter Search

```csharp
var search = new RandomSearchOptimizer<double, Matrix<double>, Vector<double>>(seed: 42);
var searchSpace = new HyperparameterSearchSpace();
searchSpace.AddContinuous("LearningRate", 0.01, 0.3);

var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
    .ConfigureModel(new GradientBoostingRegression<double>(
        new GradientBoostingRegressionOptions { NumberOfTrees = 50, MaxDepth = 3, LearningRate = 0.1 }))
    .ConfigureDataLoader(DataLoaders.FromArrays(trainFeatures, trainPrices))
    .ConfigureHyperparameterOptimizer(search, searchSpace, nTrials: 4)
    .BuildAsync();
```

Every trial trains a fresh model and is scored on rows held back from the training data. The final model is trained with
the winning values.

- **Names** are the names of options on the model or its optimizer, so `MaxDepth` and `NumberOfTrees` work too. When both
  have an option of that name, write `model.` or `optimizer.` in front of it. A name that matches nothing is an error.
- **Scoring** uses root mean squared error for numeric targets and accuracy for class labels. Pass a
  `HyperparameterSearchOptions` as the last argument to choose another metric, your own score, or cross-validation.
- **Other search methods**, such as `BayesianOptimizer` and `GridSearchOptimizer`, are used the same way.

## Running the Sample

```bash
cd samples/regression/PricePrediction
dotnet run
```

## Key Metrics

| Metric | Description | Ideal Value |
|--------|-------------|-------------|
| **R2** | Share of the price variation the model explains | Closer to 1.0 |
| **MAE** | Average prediction error in dollars | Lower is better |
| **RMSE** | Like MAE, but large errors count more | Lower is better |

## Next Steps

- [DemandForecasting](../DemandForecasting/) - Time-aware regression with prediction intervals
- [BasicRegression](../../getting-started/BasicRegression/) - Simpler regression example
- [IrisClassification](../../classification/MultiClassification/IrisClassification/) - Classification example
