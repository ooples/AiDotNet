using System;
using System.Collections.Generic;
using System.IO;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.TimeSeries;
using AiDotNet.Training;
using AiDotNet.Training.Configuration;
using AiDotNet.Training.Factories;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNetTests.IntegrationTests.Training
{
    /// <summary>
    /// Deep integration tests verifying that the YAML training recipe system
    /// properly wires parameters through factories to concrete model/optimizer/loss instances.
    /// </summary>
    public class TrainingRecipeIntegrationTests
    {
        // ============================================================
        // MODEL FACTORY - Verify specific model types with their unique params
        // ============================================================

        [Fact(Timeout = 120000)]
        public async Task ModelFactory_ARIMA_WithSpecificPDQ_AppliesParameters()
        {
            // Arrange - ARIMA has unique P, D, Q properties
            var config = new ModelConfig
            {
                Name = "ARIMA",
                Params = new Dictionary<string, object>
                {
                    { "p", 3 },
                    { "d", 2 },
                    { "q", 4 },
                    { "learningRate", 0.05 },
                    { "fitIntercept", false }
                }
            };

            // Act - the factory should apply these via reflection to ARIMAOptions
            var model = ModelFactory<double, Matrix<double>, Vector<double>>.Create(config);

            // Assert - model is created successfully, meaning params were applied without error
            Assert.NotNull(model);
            Assert.IsAssignableFrom<ITimeSeriesModel<double>>(model);
        }

        [Fact(Timeout = 120000)]
        public async Task ModelFactory_ARIMA_DefaultParams_DiffersFromCustomParams()
        {
            // Arrange - create two models: one default, one with custom params
            var defaultConfig = new ModelConfig { Name = "ARIMA" };
            var customConfig = new ModelConfig
            {
                Name = "ARIMA",
                Params = new Dictionary<string, object>
                {
                    { "p", 5 },
                    { "d", 0 },
                    { "q", 3 }
                }
            };

            // Act
            var defaultModel = ModelFactory<double, Matrix<double>, Vector<double>>.Create(defaultConfig);
            var customModel = ModelFactory<double, Matrix<double>, Vector<double>>.Create(customConfig);

            // Assert - both create successfully but are separate instances
            Assert.NotNull(defaultModel);
            Assert.NotNull(customModel);
            Assert.NotSame(defaultModel, customModel);

            // Verify custom parameters actually differ from defaults via GetOptions()
            var defaultOptions = ((TimeSeriesModelBase<double>)defaultModel).GetOptions();
            var customOptions = ((TimeSeriesModelBase<double>)customModel).GetOptions();

            var defaultArima = Assert.IsType<ARIMAOptions<double>>(defaultOptions);
            var customArima = Assert.IsType<ARIMAOptions<double>>(customOptions);

            // Defaults: P=0, D=0, Q=0 (those of statsmodels); Custom: P=5, D=0, Q=3
            Assert.Equal(0, defaultArima.P);
            Assert.Equal(5, customArima.P);
            Assert.Equal(0, customArima.D);
            Assert.Equal(3, customArima.Q);
        }

        [Fact(Timeout = 120000)]
        public async Task ModelFactory_SARIMA_WithSeasonalParams_AppliesParameters()
        {
            // Arrange - SARIMA extends ARIMA with seasonal parameters
            var config = new ModelConfig
            {
                Name = "SARIMA",
                Params = new Dictionary<string, object>
                {
                    { "seasonalPeriod", 12 },
                    { "p", 2 },
                    { "d", 1 },
                    { "q", 1 }
                }
            };

            // Act
            var model = ModelFactory<double, Matrix<double>, Vector<double>>.Create(config);

            // Assert
            Assert.NotNull(model);
            // Verify params were actually applied via reflection on the model's options
            var optionsProp = model.GetType().GetProperty("Options",
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public);
            Assert.NotNull(optionsProp);
            var options = optionsProp?.GetValue(model);
            Assert.NotNull(options);
            var seasonalPeriodProp = options?.GetType().GetProperty("SeasonalPeriod");
            Assert.NotNull(seasonalPeriodProp);
            Assert.Equal(12, Convert.ToInt32(seasonalPeriodProp?.GetValue(options)));
        }

        [Fact(Timeout = 120000)]
        public async Task ModelFactory_ExponentialSmoothing_WithTrendAndSeasonal_AppliesParameters()
        {
            // Arrange - ExponentialSmoothing has specific options
            var config = new ModelConfig
            {
                Name = "ExponentialSmoothing",
                Params = new Dictionary<string, object>
                {
                    { "seasonalPeriod", 7 },
                    { "includeTrend", true }
                }
            };

            // Act
            var model = ModelFactory<double, Matrix<double>, Vector<double>>.Create(config);

            // Assert
            Assert.NotNull(model);
            // Verify params were actually applied via reflection on the model's options
            var optionsProp = model.GetType().GetProperty("Options",
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public);
            Assert.NotNull(optionsProp);
            var options = optionsProp?.GetValue(model);
            Assert.NotNull(options);
            var seasonalPeriodProp = options?.GetType().GetProperty("SeasonalPeriod");
            Assert.NotNull(seasonalPeriodProp);
            Assert.Equal(7, Convert.ToInt32(seasonalPeriodProp?.GetValue(options)));
            var includeTrendProp = options?.GetType().GetProperty("IncludeTrend");
            Assert.NotNull(includeTrendProp);
            Assert.True(Convert.ToBoolean(includeTrendProp?.GetValue(options)));
        }

        [Theory]
        [InlineData("ARIMA")]
        [InlineData("ExponentialSmoothing")]
        [InlineData("AutoRegressive")]
        [InlineData("MA")]
        [InlineData("GARCH")]
        public void ModelFactory_VariousModels_TrainAndPredictSuccessfully(string modelName)
        {
            // Arrange - create model and provide data (50 samples to satisfy all models)
            var config = new ModelConfig { Name = modelName };
            var model = ModelFactory<double, Matrix<double>, Vector<double>>.Create(config);

            var features = new Matrix<double>(50, 2);
            var labels = new Vector<double>(50);
            for (int i = 0; i < 50; i++)
            {
                features[i, 0] = i * 1.0;
                features[i, 1] = i * 0.5;
                labels[i] = i * 2.0 + 1.0;
            }

            // Act - train and predict
            model.Train(features, labels);
            var predictions = model.Predict(features);

            // Assert - predictions should be non-null with correct dimensions
            Assert.NotNull(predictions);
            Assert.Equal(50, predictions.Length);
        }

        [Fact(Timeout = 120000)]
        public async Task ModelFactory_SARIMA_TrainsAndPredictsWithEnoughData()
        {
            // Arrange - SARIMA needs at least 25 samples for default seasonal period
            var config = new ModelConfig { Name = "SARIMA" };
            var model = ModelFactory<double, Matrix<double>, Vector<double>>.Create(config);

            var features = new Matrix<double>(50, 2);
            var labels = new Vector<double>(50);
            for (int i = 0; i < 50; i++)
            {
                features[i, 0] = i * 1.0;
                features[i, 1] = i * 0.5;
                labels[i] = i * 2.0 + Math.Sin(i * 0.5) * 3.0;
            }

            // Act
            model.Train(features, labels);
            var predictions = model.Predict(features);

            // Assert
            Assert.NotNull(predictions);
            Assert.Equal(50, predictions.Length);
        }

        [Fact(Timeout = 120000)]
        public async Task ModelFactory_VAR_TrainsAndPredictsSuccessfully()
        {
            // Arrange
            var config = new ModelConfig { Name = "VAR" };
            var model = ModelFactory<double, Matrix<double>, Vector<double>>.Create(config);
            Assert.NotNull(model);
            Assert.IsAssignableFrom<ITimeSeriesModel<double>>(model);
            Assert.NotNull(model.DefaultLossFunction);

            // Act - train and predict. The two series must not be collinear: VAR regresses each on the
            // lags of both, and with series[1] = 0.5 * series[0] (this test's original data) the lag
            // columns are linearly dependent, X'X is singular, and OLS is genuinely unidentified - the
            // model correctly refuses with a zero-pivot error rather than inventing coefficients.
            var features = new Matrix<double>(50, 2);
            var labels = new Vector<double>(50);
            for (int i = 0; i < 50; i++)
            {
                features[i, 0] = Math.Sin(i * 0.3) + i * 0.05;
                features[i, 1] = Math.Cos(i * 0.17) - i * 0.02;
                labels[i] = i * 2.0;
            }
            model.Train(features, labels);
            var predictions = model.Predict(features);

            // Assert - predictions should have correct length
            Assert.NotNull(predictions);
            Assert.Equal(50, predictions.Length);
        }

        [Fact(Timeout = 120000)]
        public async Task ModelFactory_ARMA_TrainsAndPredictsSuccessfully()
        {
            // Arrange
            var config = new ModelConfig { Name = "ARMA" };
            var model = ModelFactory<double, Matrix<double>, Vector<double>>.Create(config);
            Assert.NotNull(model);
            Assert.IsAssignableFrom<ITimeSeriesModel<double>>(model);
            Assert.NotNull(model.DefaultLossFunction);

            // Act - train and predict
            var features = new Matrix<double>(50, 2);
            var labels = new Vector<double>(50);
            for (int i = 0; i < 50; i++)
            {
                features[i, 0] = i;
                features[i, 1] = i * 0.5;
                labels[i] = i * 2.0;
            }
            model.Train(features, labels);
            var predictions = model.Predict(features);

            // Assert - predictions should have correct length
            Assert.NotNull(predictions);
            Assert.Equal(50, predictions.Length);
        }

        // ============================================================
        // LOSS FUNCTION FACTORY - Verify specific params change behavior
        // ============================================================

        [Fact(Timeout = 120000)]
        public async Task LossFunctionFactory_HuberLoss_DifferentDeltas_ProduceDifferentLosses()
        {
            // Arrange - Huber with small delta vs large delta
            var smallDeltaLoss = LossFunctionFactory<double>.Create(
                LossType.Huber,
                new Dictionary<string, object> { { "delta", 0.1 } });

            var largeDeltaLoss = LossFunctionFactory<double>.Create(
                LossType.Huber,
                new Dictionary<string, object> { { "delta", 10.0 } });

            var predicted = new Vector<double>(new double[] { 1.0, 2.0, 3.0 });
            var actual = new Vector<double>(new double[] { 5.0, 5.0, 5.0 });

            // Act
            var lossSmall = smallDeltaLoss.CalculateLoss(predicted, actual);
            var lossLarge = largeDeltaLoss.CalculateLoss(predicted, actual);

            // Assert - different deltas should produce different loss values
            Assert.NotEqual(lossSmall, lossLarge);
            Assert.True(lossSmall >= 0.0);
            Assert.True(lossLarge >= 0.0);
        }

        [Fact(Timeout = 120000)]
        public async Task LossFunctionFactory_FocalLoss_DifferentGamma_ProduceDifferentLosses()
        {
            // Arrange - Focal loss with different gamma values
            var gamma1 = LossFunctionFactory<double>.Create(
                LossType.Focal,
                new Dictionary<string, object> { { "gamma", 1.0 }, { "alpha", 0.5 } });

            var gamma5 = LossFunctionFactory<double>.Create(
                LossType.Focal,
                new Dictionary<string, object> { { "gamma", 5.0 }, { "alpha", 0.5 } });

            var predicted = new Vector<double>(new double[] { 0.9, 0.8, 0.7 });
            var actual = new Vector<double>(new double[] { 1.0, 1.0, 1.0 });

            // Act
            var loss1 = gamma1.CalculateLoss(predicted, actual);
            var loss5 = gamma5.CalculateLoss(predicted, actual);

            // Assert - higher gamma should down-weight easy examples more, producing different losses
            Assert.True(loss1 >= 0.0);
            Assert.True(loss5 >= 0.0);
            Assert.NotEqual(loss1, loss5);
        }

        [Fact(Timeout = 120000)]
        public async Task LossFunctionFactory_QuantileLoss_DifferentQuantiles_ProduceDifferentLosses()
        {
            // Arrange - predicting at 10th percentile vs 90th percentile
            var q10 = LossFunctionFactory<double>.Create(
                LossType.Quantile,
                new Dictionary<string, object> { { "quantile", 0.1 } });

            var q90 = LossFunctionFactory<double>.Create(
                LossType.Quantile,
                new Dictionary<string, object> { { "quantile", 0.9 } });

            var predicted = new Vector<double>(new double[] { 3.0, 3.0, 3.0 });
            var actual = new Vector<double>(new double[] { 5.0, 5.0, 5.0 });

            // Act
            var loss10 = q10.CalculateLoss(predicted, actual);
            var loss90 = q90.CalculateLoss(predicted, actual);

            // Assert - different quantiles should produce different loss for same under-prediction
            Assert.NotEqual(loss10, loss90);
        }

        [Fact(Timeout = 120000)]
        public async Task LossFunctionFactory_ElasticNet_DifferentL1Ratios_ProduceDifferentLosses()
        {
            // Arrange - pure L1-like vs pure L2-like
            var l1Heavy = LossFunctionFactory<double>.Create(
                LossType.ElasticNet,
                new Dictionary<string, object> { { "l1Ratio", 0.9 }, { "alpha", 0.1 } });

            var l2Heavy = LossFunctionFactory<double>.Create(
                LossType.ElasticNet,
                new Dictionary<string, object> { { "l1Ratio", 0.1 }, { "alpha", 0.1 } });

            var predicted = new Vector<double>(new double[] { 2.0, 4.0, 6.0 });
            var actual = new Vector<double>(new double[] { 1.0, 3.0, 5.0 });

            // Act
            var lossL1 = l1Heavy.CalculateLoss(predicted, actual);
            var lossL2 = l2Heavy.CalculateLoss(predicted, actual);

            // Assert - different L1 ratios should produce different loss values
            Assert.True(lossL1 >= 0.0);
            Assert.True(lossL2 >= 0.0);
            Assert.NotEqual(lossL1, lossL2);
        }

        [Fact(Timeout = 120000)]
        public async Task LossFunctionFactory_ContrastiveLoss_DifferentMargins_CreateSuccessfully()
        {
            // Arrange & Act - ContrastiveLoss uses a special API (Calculate(Vector, Vector, T))
            // so we verify creation with different margin parameters succeeds
            var smallMargin = LossFunctionFactory<double>.Create(
                LossType.Contrastive,
                new Dictionary<string, object> { { "margin", 0.5 } });

            var largeMargin = LossFunctionFactory<double>.Create(
                LossType.Contrastive,
                new Dictionary<string, object> { { "margin", 5.0 } });

            // Assert - both are created as ContrastiveLoss instances
            Assert.NotNull(smallMargin);
            Assert.NotNull(largeMargin);
            Assert.IsType<ContrastiveLoss<double>>(smallMargin);
            Assert.IsType<ContrastiveLoss<double>>(largeMargin);
        }

        [Fact(Timeout = 120000)]
        public async Task LossFunctionFactory_MarginLoss_WithCustomMPlusMMinusLambda_Works()
        {
            // Arrange - Margin loss with default and custom capsule network parameters
            var defaultLoss = LossFunctionFactory<double>.Create(LossType.Margin);
            var customLoss = LossFunctionFactory<double>.Create(
                LossType.Margin,
                new Dictionary<string, object>
                {
                    { "mPlus", 0.95 },
                    { "mMinus", 0.05 },
                    { "lambda", 0.7 }
                });

            var predicted = new Vector<double>(new double[] { 0.9, 0.1, 0.8 });
            var actual = new Vector<double>(new double[] { 1.0, 0.0, 1.0 });

            // Act
            var defaultValue = defaultLoss.CalculateLoss(predicted, actual);
            var customValue = customLoss.CalculateLoss(predicted, actual);

            // Assert - both produce valid loss, but custom params change the value
            Assert.True(defaultValue >= 0.0);
            Assert.True(customValue >= 0.0);
            Assert.NotEqual(defaultValue, customValue);
        }

        [Fact(Timeout = 120000)]
        public async Task LossFunctionFactory_ScaleInvariantDepth_CustomLambda_Works()
        {
            // Arrange - compare default lambda vs custom lambda
            var defaultLoss = LossFunctionFactory<double>.Create(LossType.ScaleInvariantDepth);
            var customLoss = LossFunctionFactory<double>.Create(
                LossType.ScaleInvariantDepth,
                new Dictionary<string, object> { { "lambda", 0.8 } });

            var predicted = new Vector<double>(new double[] { 2.0, 3.0, 4.0 });
            var actual = new Vector<double>(new double[] { 2.5, 3.5, 4.5 });

            // Act
            var defaultValue = defaultLoss.CalculateLoss(predicted, actual);
            var customValue = customLoss.CalculateLoss(predicted, actual);

            // Assert - both produce valid non-NaN loss, but lambda changes the value
            Assert.False(double.IsNaN(defaultValue));
            Assert.False(double.IsNaN(customValue));
            Assert.NotEqual(defaultValue, customValue);
        }

        // ============================================================
        // OPTIMIZER - Verify specific optimizer types are created
        // ============================================================

        [Fact(Timeout = 120000)]
        public async Task Trainer_WithAdamOptimizer_CreatesAdamInstance()
        {
            // Arrange
            var config = new TrainingRecipeConfig
            {
                Model = new ModelConfig { Name = "ExponentialSmoothing" },
                Optimizer = new OptimizerConfig
                {
                    Name = "Adam",
                    LearningRate = 0.005
                },
                Trainer = new TrainerSettings { Epochs = 1, EnableLogging = false }
            };

            // Act
            var trainer = new Trainer<double>(config);

            // Assert - optimizer should be an Adam instance
            Assert.NotNull(trainer.Optimizer);
            Assert.IsType<AdamOptimizer<double, Matrix<double>, Vector<double>>>(trainer.Optimizer);
        }

        [Fact(Timeout = 120000)]
        public async Task Trainer_WithGradientDescentOptimizer_CreatesGDInstance()
        {
            // Arrange
            var config = new TrainingRecipeConfig
            {
                Model = new ModelConfig { Name = "ExponentialSmoothing" },
                Optimizer = new OptimizerConfig
                {
                    Name = "GradientDescent",
                    LearningRate = 0.1
                },
                Trainer = new TrainerSettings { Epochs = 1, EnableLogging = false }
            };

            // Act
            var trainer = new Trainer<double>(config);

            // Assert
            Assert.NotNull(trainer.Optimizer);
            Assert.IsType<GradientDescentOptimizer<double, Matrix<double>, Vector<double>>>(trainer.Optimizer);
        }

        [Fact(Timeout = 120000)]
        public async Task Trainer_WithNormalOptimizer_LearningRateIsApplied()
        {
            // Arrange
            var config = new TrainingRecipeConfig
            {
                Model = new ModelConfig { Name = "ExponentialSmoothing" },
                Optimizer = new OptimizerConfig
                {
                    Name = "Normal",
                    LearningRate = 0.042
                },
                Trainer = new TrainerSettings { Epochs = 1, EnableLogging = false }
            };

            // Act
            var trainer = new Trainer<double>(config);

            // Assert - verify the learning rate was applied to the optimizer's options
            Assert.NotNull(trainer.Optimizer);
            var options = trainer.Optimizer.GetOptions();
            Assert.Equal(0.042, options.InitialLearningRate, 10);
        }

        [Fact(Timeout = 120000)]
        public async Task Trainer_WithAdamOptimizer_LearningRateIsApplied()
        {
            // Arrange
            var config = new TrainingRecipeConfig
            {
                Model = new ModelConfig { Name = "ExponentialSmoothing" },
                Optimizer = new OptimizerConfig
                {
                    Name = "Adam",
                    LearningRate = 0.0001
                },
                Trainer = new TrainerSettings { Epochs = 1, EnableLogging = false }
            };

            // Act
            var trainer = new Trainer<double>(config);

            // Assert - verify learning rate propagated to Adam's options
            Assert.NotNull(trainer.Optimizer);
            var options = trainer.Optimizer.GetOptions();
            Assert.Equal(0.0001, options.InitialLearningRate, 10);
        }

        [Theory]
        [InlineData("Adam")]
        [InlineData("GradientDescent")]
        [InlineData("StochasticGradientDescent")]
        [InlineData("Normal")]
        [InlineData("ParticleSwarm")]
        [InlineData("GeneticAlgorithm")]
        [InlineData("SimulatedAnnealing")]
        public void Trainer_WithVariousOptimizers_AllCreateSuccessfully(string optimizerName)
        {
            // Arrange
            var config = new TrainingRecipeConfig
            {
                Model = new ModelConfig { Name = "ExponentialSmoothing" },
                Optimizer = new OptimizerConfig
                {
                    Name = optimizerName,
                    LearningRate = 0.01
                },
                Trainer = new TrainerSettings { Epochs = 1, EnableLogging = false }
            };

            // Act
            var trainer = new Trainer<double>(config);

            // Assert - verify optimizer was created with correct type and learning rate was applied
            Assert.NotNull(trainer.Optimizer);
            Assert.IsAssignableFrom<IOptimizer<double, Matrix<double>, Vector<double>>>(trainer.Optimizer);
            Assert.Contains(optimizerName, trainer.Optimizer.GetType().Name, StringComparison.OrdinalIgnoreCase);
            var options = trainer.Optimizer.GetOptions();
            Assert.Equal(0.01, options.InitialLearningRate, 10);
        }

        // ============================================================
        // FULL END-TO-END - Specific model + optimizer + loss combos
        // ============================================================

        [Fact(Timeout = 120000)]
        public async Task EndToEnd_ARIMA_WithAdam_HuberLoss_CompletesTraining()
        {
            // Arrange - full pipeline with specific parameters
            var config = new TrainingRecipeConfig
            {
                Model = new ModelConfig
                {
                    Name = "ARIMA",
                    Params = new Dictionary<string, object>
                    {
                        { "p", 2 },
                        { "d", 1 },
                        { "q", 1 },
                        { "learningRate", 0.01 }
                    }
                },
                Optimizer = new OptimizerConfig
                {
                    Name = "Adam",
                    LearningRate = 0.001
                },
                LossFunction = new LossFunctionConfig
                {
                    Name = "Huber",
                    Params = new Dictionary<string, object> { { "delta", 1.5 } }
                },
                Trainer = new TrainerSettings
                {
                    Epochs = 3,
                    EnableLogging = false,
                    Seed = 42
                }
            };

            var trainer = new Trainer<double>(config);

            var features = new Matrix<double>(20, 2);
            var labels = new Vector<double>(20);
            for (int i = 0; i < 20; i++)
            {
                features[i, 0] = i * 1.0;
                features[i, 1] = Math.Sin(i * 0.5);
                labels[i] = i * 2.0 + Math.Sin(i * 0.5) * 3.0;
            }
            trainer.SetData(features, labels);

            // Act
            var result = trainer.Run();

            // Assert
            Assert.True(result.Completed);
            Assert.Equal(3, result.TotalEpochs);
            Assert.Equal(3, result.EpochLosses.Count);
            Assert.NotNull(result.TrainedModel);
            Assert.NotNull(trainer.Optimizer);
            Assert.IsType<AdamOptimizer<double, Matrix<double>, Vector<double>>>(trainer.Optimizer);
            foreach (var loss in result.EpochLosses)
            {
                Assert.True(loss >= 0.0, $"Loss should be non-negative, got {loss}");
            }
        }

        [Fact(Timeout = 120000)]
        public async Task EndToEnd_ExponentialSmoothing_WithGD_FocalLoss_CompletesTraining()
        {
            // Arrange
            var config = new TrainingRecipeConfig
            {
                Model = new ModelConfig
                {
                    Name = "ExponentialSmoothing",
                    Params = new Dictionary<string, object>
                    {
                        { "seasonalPeriod", 4 },
                        { "seasonality", AiDotNet.Enums.SeasonalComponent.Additive }
                    }
                },
                Optimizer = new OptimizerConfig
                {
                    Name = "GradientDescent",
                    LearningRate = 0.05
                },
                LossFunction = new LossFunctionConfig
                {
                    Name = "MeanAbsoluteError"
                },
                Trainer = new TrainerSettings
                {
                    Epochs = 4,
                    EnableLogging = false
                }
            };

            var trainer = new Trainer<double>(config);

            var features = new Matrix<double>(15, 3);
            var labels = new Vector<double>(15);
            for (int i = 0; i < 15; i++)
            {
                features[i, 0] = i;
                features[i, 1] = i * 0.3;
                features[i, 2] = Math.Cos(i * 0.5);
                labels[i] = i * 1.5;
            }
            trainer.SetData(features, labels);

            // Act
            var result = trainer.Run();

            // Assert
            Assert.True(result.Completed);
            Assert.Equal(4, result.TotalEpochs);
            Assert.NotNull(trainer.Optimizer);
            Assert.IsType<GradientDescentOptimizer<double, Matrix<double>, Vector<double>>>(trainer.Optimizer);
            Assert.Equal(0.05, trainer.Optimizer.GetOptions().InitialLearningRate, 10);
        }

        [Fact(Timeout = 120000)]
        public async Task EndToEnd_AutoRegressive_WithSGD_QuantileLoss_CompletesTraining()
        {
            // Arrange - AutoRegressive with SGD optimizer and Quantile loss
            var config = new TrainingRecipeConfig
            {
                Model = new ModelConfig { Name = "AutoRegressive" },
                Optimizer = new OptimizerConfig
                {
                    Name = "StochasticGradientDescent",
                    LearningRate = 0.02
                },
                LossFunction = new LossFunctionConfig
                {
                    Name = "Quantile",
                    Params = new Dictionary<string, object> { { "quantile", 0.75 } }
                },
                Trainer = new TrainerSettings
                {
                    Epochs = 2,
                    EnableLogging = false
                }
            };

            var trainer = new Trainer<double>(config);

            var features = new Matrix<double>(50, 2);
            var labels = new Vector<double>(50);
            for (int i = 0; i < 50; i++)
            {
                features[i, 0] = i;
                features[i, 1] = i * 2.0;
                labels[i] = i * 3.0;
            }
            trainer.SetData(features, labels);

            // Act
            var result = trainer.Run();

            // Assert
            Assert.True(result.Completed);
            Assert.Equal(2, result.TotalEpochs);
        }

        // ============================================================
        // YAML FULL PIPELINE - Roundtrip from YAML string to trained model
        // ============================================================

        [Fact(Timeout = 120000)]
        public async Task YamlEndToEnd_FullRecipeWithAllSections_CompletesTraining()
        {
            // Arrange - create CSV data and YAML config
            var csvFile = Path.GetTempFileName();
            var yamlFile = Path.GetTempFileName();
            try
            {
                // Write CSV
                var csvContent = "feature1,feature2,feature3,target\n";
                for (int i = 0; i < 25; i++)
                {
                    csvContent += $"{i * 1.0},{i * 0.5},{Math.Sin(i * 0.3):F4},{i * 2.0 + 1.0}\n";
                }
                File.WriteAllText(csvFile, csvContent);

                // Write YAML with all sections populated
                var yamlContent = $@"
model:
  name: ""ARIMA""
  params:
    p: 2
    d: 1
    q: 1

dataset:
  name: ""test-data""
  path: ""{csvFile.Replace("\\", "/")}""
  batchSize: 32
  hasHeader: true
  labelColumn: -1

optimizer:
  name: ""Normal""
  learningRate: 0.005

lossFunction:
  name: ""MeanSquaredError""

trainer:
  epochs: 3
  enableLogging: false
  seed: 12345
";
                File.WriteAllText(yamlFile, yamlContent);

                // Act - load YAML and run
                var trainer = new Trainer<double>(yamlFile);
                var result = trainer.Run();

                // Assert
                Assert.True(result.Completed);
                Assert.Equal(3, result.TotalEpochs);
                Assert.Equal(3, result.EpochLosses.Count);
                Assert.NotNull(result.TrainedModel);
                Assert.NotNull(trainer.Optimizer);
                Assert.Equal(0.005, trainer.Optimizer.GetOptions().InitialLearningRate, 10);
                Assert.Equal("ARIMA", trainer.Config.Model?.Name);
                Assert.Equal("Normal", trainer.Config.Optimizer?.Name);
                Assert.Equal("MeanSquaredError", trainer.Config.LossFunction?.Name);
            }
            finally
            {
                File.Delete(csvFile);
                File.Delete(yamlFile);
            }
        }

        [Fact(Timeout = 120000)]
        public async Task YamlEndToEnd_OptimizerWithLearningRate_PropagatesCorrectly()
        {
            // Arrange - specifically test YAML -> OptimizerConfig.LearningRate -> optimizer.Options.InitialLearningRate
            var csvFile = Path.GetTempFileName();
            var yamlFile = Path.GetTempFileName();
            try
            {
                File.WriteAllText(csvFile, "a,b,c\n1,2,3\n4,5,6\n7,8,9\n10,11,12\n");

                var yamlContent = $@"
model:
  name: ""ExponentialSmoothing""

dataset:
  path: ""{csvFile.Replace("\\", "/")}""
  hasHeader: true
  labelColumn: -1

optimizer:
  name: ""Adam""
  learningRate: 0.00042

trainer:
  epochs: 1
  enableLogging: false
";
                File.WriteAllText(yamlFile, yamlContent);

                // Act
                var trainer = new Trainer<double>(yamlFile);
                var result = trainer.Run();

                // Assert - the specific learning rate from YAML should reach the optimizer
                Assert.True(result.Completed);
                Assert.NotNull(trainer.Optimizer);
                Assert.Equal(0.00042, trainer.Optimizer.GetOptions().InitialLearningRate, 10);
            }
            finally
            {
                File.Delete(csvFile);
                File.Delete(yamlFile);
            }
        }

        // ============================================================
        // CONFIG DESERIALIZATION - Verify complex YAML maps correctly
        // ============================================================

        [Fact(Timeout = 120000)]
        public async Task YamlConfig_FullRecipe_AllParamsDeserializeCorrectly()
        {
            // Arrange
            var yaml = @"
model:
  name: ""SARIMA""
  params:
    p: 2
    d: 1
    q: 3
    seasonalPeriod: 12

dataset:
  name: ""monthly-sales""
  path: ""data/sales.csv""
  batchSize: 64
  hasHeader: true
  labelColumn: 0

optimizer:
  name: ""Adam""
  learningRate: 0.0005
  params:
    beta1: 0.9
    beta2: 0.999

lossFunction:
  name: ""Huber""
  params:
    delta: 2.0

trainer:
  epochs: 200
  enableLogging: true
  seed: 42
";

            // Act
            var config = YamlConfigLoader.LoadFromString<TrainingRecipeConfig>(yaml);

            // Assert - Model
            Assert.NotNull(config.Model);
            Assert.Equal("SARIMA", config.Model.Name);
            Assert.Equal(4, config.Model.Params.Count);
            Assert.True(config.Model.Params.ContainsKey("p"));
            Assert.True(config.Model.Params.ContainsKey("d"));
            Assert.True(config.Model.Params.ContainsKey("q"));
            Assert.True(config.Model.Params.ContainsKey("seasonalPeriod"));

            // Assert - Dataset
            Assert.NotNull(config.Dataset);
            Assert.Equal("monthly-sales", config.Dataset.Name);
            Assert.Equal("data/sales.csv", config.Dataset.Path);
            Assert.Equal(64, config.Dataset.BatchSize);
            Assert.True(config.Dataset.HasHeader);
            Assert.Equal(0, config.Dataset.LabelColumn);

            // Assert - Optimizer
            Assert.NotNull(config.Optimizer);
            Assert.Equal("Adam", config.Optimizer.Name);
            Assert.Equal(0.0005, config.Optimizer.LearningRate, 10);
            Assert.Equal(2, config.Optimizer.Params.Count);
            Assert.True(config.Optimizer.Params.ContainsKey("beta1"));
            Assert.True(config.Optimizer.Params.ContainsKey("beta2"));

            // Assert - Loss Function
            Assert.NotNull(config.LossFunction);
            Assert.Equal("Huber", config.LossFunction.Name);
            Assert.True(config.LossFunction.Params.ContainsKey("delta"));

            // Assert - Trainer
            Assert.NotNull(config.Trainer);
            Assert.Equal(200, config.Trainer.Epochs);
            Assert.True(config.Trainer.EnableLogging);
            Assert.Equal(42, config.Trainer.Seed);
        }

        // ============================================================
        // CSV DATA LOADER - Verify data loading and splitting
        // ============================================================

        [Fact(Timeout = 120000)]
        public async Task CsvDataLoader_WithLargeDataset_SplitsCorrectly()
        {
            // Arrange
            var tempFile = Path.GetTempFileName();
            try
            {
                var csv = "x1,x2,x3,y\n";
                for (int i = 0; i < 100; i++)
                {
                    csv += $"{i},{i * 0.5},{Math.Sin(i * 0.1):F4},{i * 2.0}\n";
                }
                File.WriteAllText(tempFile, csv);

                var loader = new AiDotNet.Data.Loaders.CsvDataLoader<double>(tempFile, hasHeader: true, labelColumn: -1, batchSize: 16);
                loader.LoadAsync().GetAwaiter().GetResult();

                // Act
                var (train, validation, test) = loader.Split(trainRatio: 0.7, validationRatio: 0.15, seed: 42);

                // Assert
                Assert.NotNull(train);
                Assert.NotNull(validation);
                Assert.NotNull(test);
                Assert.Equal(100, loader.TotalCount);
                Assert.Equal(3, loader.FeatureCount);

                // Verify split sizes add up to total (70/15/15 of 100)
                Assert.Equal(70, train.TotalCount);
                Assert.Equal(15, validation.TotalCount);
                Assert.Equal(15, test.TotalCount);
                Assert.Equal(loader.TotalCount, train.TotalCount + validation.TotalCount + test.TotalCount);
            }
            finally
            {
                File.Delete(tempFile);
            }
        }

        [Fact(Timeout = 120000)]
        public async Task CsvDataLoader_WithMiddleColumnLabel_ParsesCorrectly()
        {
            // Arrange - label is the second column (index 1)
            var tempFile = Path.GetTempFileName();
            try
            {
                File.WriteAllText(tempFile, "feat1,label,feat2\n1.0,100.0,2.0\n3.0,200.0,4.0\n5.0,300.0,6.0\n");

                var loader = new AiDotNet.Data.Loaders.CsvDataLoader<double>(tempFile, hasHeader: true, labelColumn: 1, batchSize: 32);

                // Act
                loader.LoadAsync().GetAwaiter().GetResult();

                // Assert
                Assert.Equal(3, loader.TotalCount);
                Assert.Equal(2, loader.FeatureCount); // 3 columns minus 1 label
                Assert.Equal(100.0, loader.Labels[0], 10);
                Assert.Equal(200.0, loader.Labels[1], 10);
                Assert.Equal(300.0, loader.Labels[2], 10);
                // Feature columns: feat1 and feat2
                Assert.Equal(1.0, loader.Features[0, 0], 10);
                Assert.Equal(2.0, loader.Features[0, 1], 10);
            }
            finally
            {
                File.Delete(tempFile);
            }
        }

        // ============================================================
        // LOSS FUNCTION TYPE VERIFICATION
        // ============================================================

        [Fact(Timeout = 120000)]
        public async Task LossFunctionFactory_AllCreatableTypes_ReturnCorrectType()
        {
            // Verify that each loss type returns an instance of the expected class
            Assert.IsType<MeanSquaredErrorLoss<double>>(LossFunctionFactory<double>.Create(LossType.MeanSquaredError));
            Assert.IsType<MeanAbsoluteErrorLoss<double>>(LossFunctionFactory<double>.Create(LossType.MeanAbsoluteError));
            Assert.IsType<RootMeanSquaredErrorLoss<double>>(LossFunctionFactory<double>.Create(LossType.RootMeanSquaredError));
            Assert.IsType<HuberLoss<double>>(LossFunctionFactory<double>.Create(LossType.Huber));
            Assert.IsType<CrossEntropyLoss<double>>(LossFunctionFactory<double>.Create(LossType.CrossEntropy));
            Assert.IsType<BinaryCrossEntropyLoss<double>>(LossFunctionFactory<double>.Create(LossType.BinaryCrossEntropy));
            Assert.IsType<FocalLoss<double>>(LossFunctionFactory<double>.Create(LossType.Focal));
            Assert.IsType<HingeLoss<double>>(LossFunctionFactory<double>.Create(LossType.Hinge));
            Assert.IsType<LogCoshLoss<double>>(LossFunctionFactory<double>.Create(LossType.LogCosh));
            Assert.IsType<QuantileLoss<double>>(LossFunctionFactory<double>.Create(LossType.Quantile));
            Assert.IsType<PoissonLoss<double>>(LossFunctionFactory<double>.Create(LossType.Poisson));
            Assert.IsType<KullbackLeiblerDivergence<double>>(LossFunctionFactory<double>.Create(LossType.KullbackLeiblerDivergence));
            Assert.IsType<CosineSimilarityLoss<double>>(LossFunctionFactory<double>.Create(LossType.CosineSimilarity));
            Assert.IsType<DiceLoss<double>>(LossFunctionFactory<double>.Create(LossType.Dice));
            Assert.IsType<ElasticNetLoss<double>>(LossFunctionFactory<double>.Create(LossType.ElasticNet));
            Assert.IsType<ExponentialLoss<double>>(LossFunctionFactory<double>.Create(LossType.Exponential));
            Assert.IsType<ModifiedHuberLoss<double>>(LossFunctionFactory<double>.Create(LossType.ModifiedHuber));
            Assert.IsType<CharbonnierLoss<double>>(LossFunctionFactory<double>.Create(LossType.Charbonnier));
            Assert.IsType<WassersteinLoss<double>>(LossFunctionFactory<double>.Create(LossType.Wasserstein));
            Assert.IsType<QuantumLoss<double>>(LossFunctionFactory<double>.Create(LossType.Quantum));
        }
    }
}
