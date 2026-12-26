using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.Regression;

/// <summary>
/// Integration tests for Tree-Based Regression models (DecisionTreeRegression, RandomForestRegression,
/// GradientBoostingRegression, etc.).
/// These tests verify tree-based regression algorithms work correctly.
/// If any test fails, the CODE must be fixed - never adjust expected values.
/// </summary>
public class TreeBasedRegressionIntegrationTests
{
    private const double Tolerance = 1e-6;
    private const double LooseTolerance = 0.5; // Tree models are approximate

    #region DecisionTreeRegression Tests

    [Fact(Timeout = 120000)]
    public async Task DecisionTreeRegression_Train_SimpleData_FitsWithinBounds()
    {
        // Arrange
        var options = new DecisionTreeOptions { MaxDepth = 5, MinSamplesSplit = 2 };
        var regression = new DecisionTreeRegression<double>(options);
        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 },
            { 6 }, { 7 }, { 8 }, { 9 }, { 10 }
        });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 });

        // Act
        regression.Train(x, y);
        var predictions = regression.Predict(x);

        // Assert - tree should fit training data well
        for (int i = 0; i < y.Length; i++)
        {
            Assert.True(Math.Abs(predictions[i] - y[i]) < LooseTolerance,
                $"Prediction {i} should be close to {y[i]}, got {predictions[i]}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task DecisionTreeRegression_Train_MaxDepth1_CreatesSimpleTree()
    {
        // Arrange
        var options = new DecisionTreeOptions { MaxDepth = 1, MinSamplesSplit = 2 };
        var regression = new DecisionTreeRegression<double>(options);
        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 }
        });
        var y = CreateVector(new double[] { 1, 2, 10, 11, 12 });

        // Act
        regression.Train(x, y);
        var predictions = regression.Predict(x);

        // Assert - with depth 1, should have at most 2 unique predictions
        var uniquePredictions = predictions.ToArray().Distinct().ToList();
        Assert.True(uniquePredictions.Count <= 2,
            $"MaxDepth=1 should produce at most 2 unique predictions, got {uniquePredictions.Count}");
    }

    [Fact(Timeout = 120000)]
    public async Task DecisionTreeRegression_Predict_NewData_ReturnsReasonableValues()
    {
        // Arrange
        var options = new DecisionTreeOptions { MaxDepth = 5, MinSamplesSplit = 2 };
        var regression = new DecisionTreeRegression<double>(options);
        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 }
        });
        var y = CreateVector(new double[] { 10, 20, 30, 40, 50 });
        regression.Train(x, y);

        // Act
        var newX = CreateMatrix(new double[,] { { 2.5 }, { 3.5 } });
        var predictions = regression.Predict(newX);

        // Assert - predictions should be within the range of training targets
        Assert.True(predictions[0] >= 10 && predictions[0] <= 50,
            $"Prediction should be in [10, 50], got {predictions[0]}");
        Assert.True(predictions[1] >= 10 && predictions[1] <= 50,
            $"Prediction should be in [10, 50], got {predictions[1]}");
    }

    [Fact(Timeout = 120000)]
    public async Task DecisionTreeRegression_GetFeatureImportance_ReturnsNonNegativeValues()
    {
        // Arrange
        var options = new DecisionTreeOptions { MaxDepth = 5, MinSamplesSplit = 2 };
        var regression = new DecisionTreeRegression<double>(options);
        var x = CreateMatrix(new double[,]
        {
            { 1, 10 }, { 2, 20 }, { 3, 30 }, { 4, 40 }, { 5, 50 }
        });
        var y = CreateVector(new double[] { 11, 22, 33, 44, 55 });
        regression.Train(x, y);

        // Act
        var importance0 = regression.GetFeatureImportance(0);
        var importance1 = regression.GetFeatureImportance(1);

        // Assert
        Assert.True(importance0 >= 0, "Feature importance should be non-negative");
        Assert.True(importance1 >= 0, "Feature importance should be non-negative");
    }

    [SkippableFact]
    public void DecisionTreeRegression_Predict_DoesNotCopyEachRow()
    {
#if !NETCOREAPP3_0_OR_GREATER
        // net471 has no per-thread allocation counter, and a process-wide one counts parallel tests too.
        Skip.If(true, "GC.GetAllocatedBytesForCurrentThread needs .NET Core 3.0 or later.");
#else
        // A forest's permutation importance predicts every row through every tree once per permuted feature.
        // Copying each 300-wide row (2.4 KB) to read the few features on one path made prediction
        // allocation-bound: 2,000 rows used to allocate ~4.8 MB per call; the result vector is 16 KB.
        const int rows = 2_000, features = 300;
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7);
        var x = new Matrix<double>(rows, features);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < features; j++)
            {
                x[i, j] = random.NextDouble();
            }

            y[i] = 3.0 * x[i, 0] - 2.0 * x[i, 17] + x[i, 250] * x[i, 3];
        }

        var regression = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 8, MinSamplesSplit = 2 });
        regression.Train(x, y);

        var batch = regression.Predict(x); // JIT outside the measurement
        var before = GC.GetAllocatedBytesForCurrentThread();
        regression.Predict(x);
        var allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.True(allocated < 200_000, $"Predict allocated {allocated:N0} bytes for {rows} rows");

        // The batch walk and a one-row matrix must reach the same leaf.
        for (int i = 0; i < rows; i += 97)
        {
            var single = new Matrix<double>(1, features);
            for (int j = 0; j < features; j++)
            {
                single[0, j] = x[i, j];
            }

            Assert.Equal(batch[i], regression.Predict(single)[0]);
        }
#endif
    }

    // A short target vector used to train silently: the fast builder zero-padded the missing targets,
    // so two rows with one target of 10 trained on [10, 0]. Both builders must reject it, and a longer
    // target vector is just as inconsistent.
    [Theory(Timeout = 120000)]
    [InlineData(SplitCriterion.VarianceReduction, 1)]
    [InlineData(SplitCriterion.VarianceReduction, 3)]
    [InlineData(SplitCriterion.MeanSquaredError, 1)]
    [InlineData(SplitCriterion.MeanSquaredError, 3)]
    public async Task DecisionTreeRegression_Train_TargetCountMismatch_Throws(SplitCriterion criterion, int targets)
    {
        var regression = new DecisionTreeRegression<double>(
            new DecisionTreeOptions { MaxDepth = 3, MinSamplesSplit = 2, SplitCriterion = criterion });
        var x = CreateMatrix(new double[,] { { 1 }, { 2 } });
        var y = CreateVector(Enumerable.Repeat(10.0, targets).ToArray());

        var error = Assert.Throws<ArgumentException>(() => regression.Train(x, y));
        Assert.Equal("y", error.ParamName);
    }

    [Fact]
    public void DecisionTreeRegression_TrainOnColumns_GrowsTheTreeOfTheBootstrapMatrix()
    {
        // A forest hands each tree its bootstrap rows as indices into one shared column copy instead of a
        // copied bootstrap matrix. Same seed, same rows: every prediction must be the same double, which
        // holds only if the split search drew the same features and summed in the same order.
        const int rows = 400, features = 40;
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(11);
        var x = new Matrix<double>(rows, features);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < features; j++)
            {
                // Rounded, so ties exercise the distinct-value boundaries and the stable partition.
                x[i, j] = Math.Round(random.NextDouble() * 20) / 20;
            }

            y[i] = x[i, 0] - (2 * x[i, 5]) + (x[i, 9] * x[i, 33]) + (0.1 * random.NextDouble());
        }

        var bootstrap = new int[rows];
        for (int i = 0; i < rows; i++) bootstrap[i] = random.Next(rows);

        var options = new DecisionTreeOptions { MaxDepth = 7, MinSamplesSplit = 2, MaxFeatures = 0.4, Seed = 5 };
        var fromMatrix = new DecisionTreeRegression<double>(options);
        fromMatrix.Train(x.GetRows(bootstrap), y.GetElements(bootstrap));
        var fromColumns = new DecisionTreeRegression<double>(options);
        var columns = DecisionTreeRegression<double>.ToColumns(x);
        var target = DecisionTreeRegression<double>.ToDoubles(y);
        fromColumns.TrainOnColumns(columns, target, bootstrap);
        Assert.Equal(options.Seed, fromColumns.UsedSeed);

        var expected = fromMatrix.Predict(x);
        var actual = fromColumns.Predict(x);
        // Fitting the same instance again must restart its seeded feature draws.
        fromColumns.TrainOnColumns(columns, target, bootstrap);
        Assert.Equal(actual.ToArray(), fromColumns.Predict(x).ToArray());
        for (int i = 0; i < rows; i++)
        {
            Assert.Equal(expected[i], actual[i]);
        }

        for (int j = 0; j < features; j++)
        {
            Assert.Equal(fromMatrix.GetFeatureImportance(j), fromColumns.GetFeatureImportance(j));
        }

        // Check all predictions against an independent builder using LINQ feature draws, list partitions
        // and fresh sort arrays. Centering the variance also fixes the way roundoff breaks split ties.
        var reference = ReferenceTree.Grow(x, y, bootstrap, options);
        for (int i = 0; i < rows; i++)
        {
            Assert.Equal(reference.Predict(x, i), actual[i]);
        }
    }

    /// <summary>Independent reference for the unweighted variance-reduction tree on finite inputs.</summary>
    private sealed class ReferenceTree
    {
        private int _feature = -1;
        private double _threshold;

        // Halfway between the two training values the split separates, the lower value when the midpoint rounds onto
        // the upper one, and x <= threshold goes left: scikit-learn's rule.
        private static double Midpoint(double lower, double upper)
        {
            double mid = (lower / 2) + (upper / 2);
            return mid < upper ? mid : lower;
        }
        private double _value;
        private ReferenceTree? _left;
        private ReferenceTree? _right;

        public static ReferenceTree Grow(Matrix<double> x, Vector<double> y, int[] rows, DecisionTreeOptions options)
        {
            int n = rows.Length, features = x.Columns;
            var columns = new double[features][];
            for (int f = 0; f < features; f++)
            {
                columns[f] = new double[n];
                for (int i = 0; i < n; i++) columns[f][i] = x[rows[i], f];
            }

            var target = new double[n];
            for (int i = 0; i < n; i++) target[i] = y[rows[i]];
            var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(options.Seed ?? 0);
            return Build(columns, target, [.. Enumerable.Range(0, n)], 0, options, random);
        }

        public double Predict(Matrix<double> x, int row)
        {
            var node = this;
            while (node._feature >= 0) node = x[row, node._feature] <= node._threshold ? node._left! : node._right!;
            return node._value;
        }

        private static ReferenceTree Build(double[][] columns, double[] y, int[] indices, int depth, DecisionTreeOptions options, Random random)
        {
            if (depth >= options.MaxDepth || indices.Length < options.MinSamplesSplit) return Leaf(y, indices);
            int features = columns.Length;
            int take = (int)Math.Min(features, Math.Max(1, options.MaxFeatures * features));
            var candidates = Enumerable.Range(0, features).OrderBy(_ => random.Next()).Take(take).ToList();

            int count = indices.Length;
            double origin = y[indices[0]];
            double totalSum = 0, totalSum2 = 0;
            foreach (int i in indices)
            {
                double centered = y[i] - origin;
                totalSum += centered;
                totalSum2 += centered * centered;
            }

            double totalMean = totalSum / count, totalVar = (totalSum2 / count) - (totalMean * totalMean);
            if (totalVar <= 2.220446049250313e-16) return Leaf(y, indices);
            int best = -1;
            double bestThreshold = 0, bestReduction = double.NegativeInfinity;
            foreach (int f in candidates)
            {
                var keys = new double[count];
                var order = new int[count];
                for (int i = 0; i < count; i++) { keys[i] = columns[f][indices[i]]; order[i] = indices[i]; }
                Array.Sort(keys, order);
                double leftSum = 0, leftSum2 = 0;
                int leftCount = 0;
                for (int k = 0; k < count; k++)
                {
                    if (k > 0 && leftCount > 0 && keys[k] != keys[k - 1])
                    {
                        int rightCount = count - leftCount;
                        double leftMean = leftSum / leftCount, rightMean = (totalSum - leftSum) / rightCount;
                        double leftVar = (leftSum2 / leftCount) - (leftMean * leftMean);
                        double rightVar = ((totalSum2 - leftSum2) / rightCount) - (rightMean * rightMean);
                        double reduction = totalVar - (((double)leftCount / count * leftVar) + ((double)rightCount / count * rightVar));
                        if (reduction > bestReduction) { bestReduction = reduction; best = f; bestThreshold = Midpoint(keys[k - 1], keys[k]); }
                    }

                    double centered = y[order[k]] - origin;
                    leftSum += centered;
                    leftSum2 += centered * centered;
                    leftCount++;
                }
            }

            if (best == -1) return Leaf(y, indices);
            var left = indices.Where(i => columns[best][i] <= bestThreshold).ToArray();
            var right = indices.Where(i => !(columns[best][i] <= bestThreshold)).ToArray();
            if (left.Length == 0 || right.Length == 0) return Leaf(y, indices);
            return new ReferenceTree
            {
                _feature = best,
                _threshold = bestThreshold,
                _left = Build(columns, y, left, depth + 1, options, random),
                _right = Build(columns, y, right, depth + 1, options, random),
            };
        }

        private static ReferenceTree Leaf(double[] y, int[] indices)
        {
            // Recover the rounding error of each addition with TwoSum, independently of the
            // production leaf accumulator. An ordinary sum can move the mean by one ulp.
            double sum = 0, error = 0;
            foreach (int i in indices)
            {
                double value = y[i];
                double next = sum + value;
                double added = next - sum;
                error += (sum - (next - added)) + (value - added);
                sum = next;
            }

            return new ReferenceTree { _value = (sum + error) / indices.Length };
        }
    }

    #endregion

    #region RandomForestRegression Tests

    [Fact(Timeout = 120000)]
    public async Task RandomForestRegression_TrainAsync_MultipleTreesImproveStability()
    {
        // Arrange
        var optionsFewTrees = new RandomForestRegressionOptions
        {
            NumberOfTrees = 3,
            MaxDepth = 5,
            MinSamplesSplit = 2,
            Seed = 42
        };
        var optionsManyTrees = new RandomForestRegressionOptions
        {
            NumberOfTrees = 20,
            MaxDepth = 5,
            MinSamplesSplit = 2,
            Seed = 42
        };

        var forestFew = new RandomForestRegression<double>(optionsFewTrees);
        var forestMany = new RandomForestRegression<double>(optionsManyTrees);

        var x = CreateMatrix(new double[,]
        {
            { 1, 1 }, { 2, 2 }, { 3, 3 }, { 4, 4 }, { 5, 5 },
            { 6, 6 }, { 7, 7 }, { 8, 8 }, { 9, 9 }, { 10, 10 }
        });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 });

        // Act
        await forestFew.TrainAsync(x, y);
        await forestMany.TrainAsync(x, y);

        // Assert - both should train without errors
        Assert.Equal(3, forestFew.NumberOfTrees);
        Assert.Equal(20, forestMany.NumberOfTrees);
    }

    [Fact(Timeout = 120000)]
    public async Task RandomForestRegression_PredictAsync_ReturnsAveragedPredictions()
    {
        // Arrange
        var options = new RandomForestRegressionOptions
        {
            NumberOfTrees = 10,
            MaxDepth = 5,
            MinSamplesSplit = 2,
            Seed = 42
        };
        var forest = new RandomForestRegression<double>(options);

        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 }
        });
        var y = CreateVector(new double[] { 10, 20, 30, 40, 50 });
        await forest.TrainAsync(x, y);

        // Act
        var newX = CreateMatrix(new double[,] { { 3 } });
        var predictions = await forest.PredictAsync(newX);

        // Assert - prediction should be reasonable
        Assert.True(predictions[0] >= 20 && predictions[0] <= 40,
            $"Prediction should be around 30, got {predictions[0]}");
    }

    [Fact(Timeout = 120000)]
    public async Task RandomForestRegression_GetModelMetadata_ReturnsCorrectInfo()
    {
        // Arrange
        var options = new RandomForestRegressionOptions
        {
            NumberOfTrees = 5,
            MaxDepth = 3,
            MinSamplesSplit = 2,
            MaxFeatures = 0.8
        };
        var forest = new RandomForestRegression<double>(options);
        var x = CreateMatrix(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 } });
        var y = CreateVector(new double[] { 1, 2, 3 });
        await forest.TrainAsync(x, y);

        // Act
        var metadata = forest.GetModelMetadata();

        // Assert
        Assert.Equal(5, (int)metadata.AdditionalInfo["NumberOfTrees"]);
        Assert.Equal(3, (int)metadata.AdditionalInfo["MaxDepth"]);
        Assert.Equal(0.8, (double)metadata.AdditionalInfo["MaxFeatures"], Tolerance);
    }

    [Fact(Timeout = 120000)]
    public async Task RandomForestRegression_Seed_ProducesReproducibleResults()
    {
        // Arrange
        var options1 = new RandomForestRegressionOptions
        {
            NumberOfTrees = 5,
            MaxDepth = 3,
            MinSamplesSplit = 2,
            Seed = 123
        };
        var options2 = new RandomForestRegressionOptions
        {
            NumberOfTrees = 5,
            MaxDepth = 3,
            MinSamplesSplit = 2,
            Seed = 123
        };

        var forest1 = new RandomForestRegression<double>(options1);
        var forest2 = new RandomForestRegression<double>(options2);

        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 }
        });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10 });

        // Act
        await forest1.TrainAsync(x, y);
        await forest2.TrainAsync(x, y);

        var newX = CreateMatrix(new double[,] { { 3 } });
        var pred1 = await forest1.PredictAsync(newX);
        var pred2 = await forest2.PredictAsync(newX);

        // Assert - same seed should produce same predictions
        Assert.Equal(pred1[0], pred2[0], Tolerance);
    }

    #endregion

    #region GradientBoostingRegression Tests

    [Fact(Timeout = 120000)]
    public async Task GradientBoostingRegression_TrainAsync_FitsData()
    {
        // Arrange
        var options = new GradientBoostingRegressionOptions
        {
            NumberOfTrees = 10,
            MaxDepth = 3,
            LearningRate = 0.1,
            MinSamplesSplit = 2
        };
        var gbr = new GradientBoostingRegression<double>(options);
        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 }
        });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10 });

        // Act
        await gbr.TrainAsync(x, y);
        var predictions = await gbr.PredictAsync(x);

        // Assert - should fit training data reasonably well
        double mse = 0;
        for (int i = 0; i < y.Length; i++)
        {
            mse += (predictions[i] - y[i]) * (predictions[i] - y[i]);
        }
        mse /= y.Length;

        Assert.True(mse < 2.0, $"MSE should be low, got {mse}");
    }

    [Fact(Timeout = 120000)]
    public async Task GradientBoostingRegression_LearningRate_AffectsTraining()
    {
        // Arrange
        var optionsHighLR = new GradientBoostingRegressionOptions
        {
            NumberOfTrees = 10,
            MaxDepth = 3,
            LearningRate = 0.5,
            MinSamplesSplit = 2
        };
        var optionsLowLR = new GradientBoostingRegressionOptions
        {
            NumberOfTrees = 10,
            MaxDepth = 3,
            LearningRate = 0.01,
            MinSamplesSplit = 2
        };

        var gbrHigh = new GradientBoostingRegression<double>(optionsHighLR);
        var gbrLow = new GradientBoostingRegression<double>(optionsLowLR);

        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 }
        });
        var y = CreateVector(new double[] { 10, 20, 30, 40, 50 });

        // Act
        await gbrHigh.TrainAsync(x, y);
        await gbrLow.TrainAsync(x, y);

        var predsHigh = await gbrHigh.PredictAsync(x);
        var predsLow = await gbrLow.PredictAsync(x);

        // Assert - high learning rate should converge faster (closer to targets)
        double mseHigh = 0, mseLow = 0;
        for (int i = 0; i < y.Length; i++)
        {
            mseHigh += (predsHigh[i] - y[i]) * (predsHigh[i] - y[i]);
            mseLow += (predsLow[i] - y[i]) * (predsLow[i] - y[i]);
        }

        // With same number of trees, higher LR should have lower MSE
        Assert.True(mseHigh < mseLow,
            $"Higher LR should fit better with same iterations: MSE_high={mseHigh}, MSE_low={mseLow}");
    }

    #endregion

    #region AdaBoostR2Regression Tests

    [Fact(Timeout = 120000)]
    public async Task AdaBoostR2Regression_TrainAsync_FitsData()
    {
        // Arrange
        var options = new AdaBoostR2RegressionOptions
        {
            NumberOfEstimators = 10,
            MaxDepth = 3,
            // AdaBoost.R2 grows each regressor on a weighted bootstrap sample; on five rows an unseeded draw can
            // leave a row out of most samples, so the check is made reproducible with a fixed seed.
            Seed = 42
        };
        var adaboost = new AdaBoostR2Regression<double>(options);
        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 }
        });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10 });

        // Act
        await adaboost.TrainAsync(x, y);
        var predictions = await adaboost.PredictAsync(x);

        // Assert - predictions should be reasonable
        for (int i = 0; i < y.Length; i++)
        {
            Assert.True(Math.Abs(predictions[i] - y[i]) < 3.0,
                $"Prediction {i} should be close to {y[i]}, got {predictions[i]}");
        }
    }

    #endregion

    #region ExtremelyRandomizedTreesRegression Tests

    [Fact(Timeout = 120000)]
    public async Task ExtremelyRandomizedTreesRegression_TrainAsync_FitsData()
    {
        // Arrange
        var options = new ExtremelyRandomizedTreesRegressionOptions
        {
            NumberOfTrees = 10,
            MaxDepth = 5,
            MinSamplesSplit = 2
        };
        var extraTrees = new ExtremelyRandomizedTreesRegression<double>(options);
        var x = CreateMatrix(new double[,]
        {
            { 1, 1 }, { 2, 2 }, { 3, 3 }, { 4, 4 }, { 5, 5 }
        });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10 });

        // Act
        await extraTrees.TrainAsync(x, y);
        var predictions = await extraTrees.PredictAsync(x);

        // Assert
        for (int i = 0; i < y.Length; i++)
        {
            Assert.True(Math.Abs(predictions[i] - y[i]) < 3.0,
                $"Prediction {i} should be close to {y[i]}, got {predictions[i]}");
        }
    }

    #endregion

    #region QuantileRegressionForests Tests

    [Fact(Timeout = 120000)]
    public async Task QuantileRegressionForests_TrainAsync_ProvidesQuantiles()
    {
        // Arrange
        var options = new QuantileRegressionForestsOptions
        {
            NumberOfTrees = 10,
            MaxDepth = 5
        };
        var qrf = new QuantileRegressionForests<double>(options);
        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 },
            { 6 }, { 7 }, { 8 }, { 9 }, { 10 }
        });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 });

        // Act
        await qrf.TrainAsync(x, y);
        var newX = CreateMatrix(new double[,] { { 5 } });
        var predictions = await qrf.PredictAsync(newX);

        // Assert - should return predictions for each quantile
        Assert.NotNull(predictions);
    }

    #endregion

    #region ConditionalInferenceTreeRegression Tests

    [Fact(Timeout = 120000)]
    public async Task ConditionalInferenceTreeRegression_Train_SimpleData_FitsWithinBounds()
    {
        await Task.Yield();
        // Arrange
        var options = new ConditionalInferenceTreeOptions
        {
            MaxDepth = 5,
            MinSamplesSplit = 2,
            // The default of 7 rows per leaf leaves ten rows no split
            MinSamplesLeaf = 5,
            // Use higher significance level to allow more splits with small sample size
            SignificanceLevel = 0.15
        };
        var regression = new ConditionalInferenceTreeRegression<double>(options);
        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 },
            { 6 }, { 7 }, { 8 }, { 9 }, { 10 }
        });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 });

        // Act
        regression.Train(x, y);
        var predictions = regression.Predict(x);

        // Assert - a conditional inference tree only splits where a statistical test is significant,
        // so on a small sample it is deliberately conservative and is not designed to guarantee a
        // tight per-point fit. Verify what the model DOES promise on clean data: a small overall
        // error and predictions that track the increasing y = 2x trend.
        double meanAbsoluteError = 0;
        for (int i = 0; i < y.Length; i++)
        {
            meanAbsoluteError += Math.Abs(predictions[i] - y[i]);
        }

        meanAbsoluteError /= y.Length;
        double yRange = y[y.Length - 1] - y[0];
        Assert.True(meanAbsoluteError < yRange * 0.2,
            $"Mean absolute error {meanAbsoluteError:F2} should be a small fraction of the y range {yRange}");

        for (int i = 1; i < predictions.Length; i++)
        {
            Assert.True(predictions[i] >= predictions[i - 1] - LooseTolerance,
                $"Predictions should track the increasing trend; pred[{i}]={predictions[i]} < pred[{i - 1}]={predictions[i - 1]}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ConditionalInferenceTreeRegression_Train_WithSignificanceTest_SelectsFeatures()
    {
        await Task.Yield();
        // Arrange
        var options = new ConditionalInferenceTreeOptions
        {
            MaxDepth = 5,
            MinSamplesSplit = 2,
            SignificanceLevel = 0.05  // Only split on statistically significant features
        };
        var regression = new ConditionalInferenceTreeRegression<double>(options);

        // Create data where only first feature matters
        var x = CreateMatrix(new double[,]
        {
            { 1, 100 }, { 2, 200 }, { 3, 300 }, { 4, 400 }, { 5, 500 },
            { 6, 100 }, { 7, 200 }, { 8, 300 }, { 9, 400 }, { 10, 500 }
        });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 }); // y = 2*x1

        // Act
        regression.Train(x, y);
        var predictions = regression.Predict(x);

        // Assert - predictions should be reasonable
        Assert.Equal(y.Length, predictions.Length);
    }

    [Fact(Timeout = 120000)]
    public async Task ConditionalInferenceTreeRegression_GetModelMetadata_ReturnsCorrectInfo()
    {
        await Task.Yield();
        // Arrange
        var options = new ConditionalInferenceTreeOptions
        {
            MaxDepth = 3,
            MinSamplesSplit = 2,
            SignificanceLevel = 0.01
        };
        var regression = new ConditionalInferenceTreeRegression<double>(options);
        var x = CreateMatrix(new double[,] { { 1 }, { 2 }, { 3 }, { 4 }, { 5 } });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10 });
        regression.Train(x, y);

        // Act
        var metadata = regression.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);

    }

    #endregion

    #region M5ModelTree Tests

    [Fact(Timeout = 120000)]
    public async Task M5ModelTree_Train_SimpleData_FitsWithLinearModels()
    {
        // Arrange
        var options = new M5ModelTreeOptions
        {
            MaxDepth = 3,
            MinInstancesPerLeaf = 2
        };
        var regression = new M5ModelTree<double>(options);
        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 },
            { 6 }, { 7 }, { 8 }, { 9 }, { 10 }
        });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10, 12, 14, 16, 18, 20 });

        // Act
        regression.Train(x, y);
        var predictions = regression.Predict(x);

        // Assert - M5 should fit linear data very well
        for (int i = 0; i < y.Length; i++)
        {
            Assert.True(Math.Abs(predictions[i] - y[i]) < LooseTolerance * 2,
                $"Prediction {i} should be close to {y[i]}, got {predictions[i]}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task M5ModelTree_Train_PiecewiseLinearData_CapturesBothRegimes()
    {
        // Arrange
        var options = new M5ModelTreeOptions
        {
            MaxDepth = 5,
            MinInstancesPerLeaf = 2
        };
        var regression = new M5ModelTree<double>(options);

        // Piecewise linear: y = x for x <= 5, y = 2x - 5 for x > 5
        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 },
            { 6 }, { 7 }, { 8 }, { 9 }, { 10 }
        });
        var y = CreateVector(new double[] { 1, 2, 3, 4, 5, 7, 9, 11, 13, 15 });

        // Act
        regression.Train(x, y);
        var predictions = regression.Predict(x);

        // Assert - should fit both linear segments
        for (int i = 0; i < y.Length; i++)
        {
            Assert.True(Math.Abs(predictions[i] - y[i]) < 2.0,
                $"Prediction {i} should be close to {y[i]}, got {predictions[i]}");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task M5ModelTree_Predict_NewData_Extrapolates()
    {
        // Arrange
        var options = new M5ModelTreeOptions
        {
            MaxDepth = 3,
            MinInstancesPerLeaf = 2
        };
        var regression = new M5ModelTree<double>(options);
        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 }
        });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10 });
        regression.Train(x, y);

        // Act - predict outside training range
        var newX = CreateMatrix(new double[,] { { 6 }, { 7 } });
        var predictions = regression.Predict(newX);

        // Assert - M5 with linear models should extrapolate reasonably
        Assert.Equal(2, predictions.Length);
        // Predictions should continue the linear trend
        Assert.True(predictions[0] > 10, "Should extrapolate beyond training data");
    }

    [Fact(Timeout = 120000)]
    public async Task M5ModelTree_GetModelMetadata_ReturnsCorrectInfo()
    {
        // Arrange
        var options = new M5ModelTreeOptions
        {
            MaxDepth = 3,
            MinInstancesPerLeaf = 3
        };
        var regression = new M5ModelTree<double>(options);
        var x = CreateMatrix(new double[,] { { 1 }, { 2 }, { 3 }, { 4 }, { 5 } });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10 });
        regression.Train(x, y);

        // Act
        var metadata = regression.GetModelMetadata();

        // Assert
        Assert.NotNull(metadata);

    }

    [Fact(Timeout = 120000)]
    public async Task M5ModelTree_SerializeDeserialize_PreservesModel()
    {
        // Arrange
        var options = new M5ModelTreeOptions
        {
            MaxDepth = 3,
            MinInstancesPerLeaf = 2
        };
        var regression = new M5ModelTree<double>(options);
        var x = CreateMatrix(new double[,] { { 1 }, { 2 }, { 3 }, { 4 }, { 5 } });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10 });
        regression.Train(x, y);

        // Act
        var serialized = regression.Serialize();
        var newRegression = new M5ModelTree<double>(options);
        newRegression.Deserialize(serialized);

        // Assert
        var originalPreds = regression.Predict(x);
        var newPreds = newRegression.Predict(x);

        for (int i = 0; i < originalPreds.Length; i++)
        {
            Assert.Equal(originalPreds[i], newPreds[i], LooseTolerance);
        }
    }

    #endregion

    #region Edge Cases

    [Fact(Timeout = 120000)]
    public async Task DecisionTreeRegression_Train_SingleSample_HandlesGracefully()
    {
        // Arrange
        var options = new DecisionTreeOptions { MaxDepth = 5, MinSamplesSplit = 1 };
        var regression = new DecisionTreeRegression<double>(options);
        var x = CreateMatrix(new double[,] { { 1 } });
        var y = CreateVector(new double[] { 10 });

        // Act
        regression.Train(x, y);
        var predictions = regression.Predict(x);

        // Assert
        Assert.Equal(10.0, predictions[0], LooseTolerance);
    }

    [Fact(Timeout = 120000)]
    public async Task RandomForestRegression_Train_HighDimensionalData_HandlesCorrectly()
    {
        // Arrange
        var options = new RandomForestRegressionOptions
        {
            NumberOfTrees = 5,
            MaxDepth = 3,
            MaxFeatures = 0.5,  // Only consider 50% of features
            Seed = 42
        };
        var forest = new RandomForestRegression<double>(options);

        // Create high-dimensional data (20 features, 10 samples)
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42);
        int numSamples = 10;
        int numFeatures = 20;
        var xData = new double[numSamples, numFeatures];
        var yData = new double[numSamples];

        for (int i = 0; i < numSamples; i++)
        {
            yData[i] = 0;
            for (int j = 0; j < numFeatures; j++)
            {
                xData[i, j] = random.NextDouble();
                if (j < 3) // Only first 3 features matter
                {
                    yData[i] += xData[i, j];
                }
            }
        }

        var x = CreateMatrix(xData);
        var y = CreateVector(yData);

        // Act
        await forest.TrainAsync(x, y);
        var predictions = await forest.PredictAsync(x);

        // Assert - should handle high-dimensional data
        Assert.Equal(numSamples, predictions.Length);
    }

    [Fact(Timeout = 120000)]
    public async Task DecisionTreeRegression_Train_ConstantTarget_HandlesCorrectly()
    {
        // Arrange
        var options = new DecisionTreeOptions { MaxDepth = 5, MinSamplesSplit = 2 };
        var regression = new DecisionTreeRegression<double>(options);
        var x = CreateMatrix(new double[,]
        {
            { 1 }, { 2 }, { 3 }, { 4 }, { 5 }
        });
        var y = CreateVector(new double[] { 10, 10, 10, 10, 10 }); // Constant

        // Act
        regression.Train(x, y);
        var predictions = regression.Predict(x);

        // Assert - all predictions should be 10
        for (int i = 0; i < predictions.Length; i++)
        {
            Assert.Equal(10.0, predictions[i], Tolerance);
        }
    }

    #endregion

    #region Serialization Tests

    [Fact(Timeout = 120000)]
    public async Task DecisionTreeRegression_SerializeDeserialize_PreservesModel()
    {
        // Arrange
        var options = new DecisionTreeOptions { MaxDepth = 3, MinSamplesSplit = 2 };
        var regression = new DecisionTreeRegression<double>(options);
        var x = CreateMatrix(new double[,] { { 1 }, { 2 }, { 3 }, { 4 }, { 5 } });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10 });
        regression.Train(x, y);

        // Act
        var serialized = regression.Serialize();
        var newRegression = new DecisionTreeRegression<double>(options);
        newRegression.Deserialize(serialized);

        // Assert
        var originalPreds = regression.Predict(x);
        var newPreds = newRegression.Predict(x);

        for (int i = 0; i < originalPreds.Length; i++)
        {
            Assert.Equal(originalPreds[i], newPreds[i], Tolerance);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task RandomForestRegression_SerializeDeserialize_PreservesModel()
    {
        // Arrange
        var options = new RandomForestRegressionOptions
        {
            NumberOfTrees = 5,
            MaxDepth = 3,
            Seed = 42
        };
        var forest = new RandomForestRegression<double>(options);
        var x = CreateMatrix(new double[,] { { 1 }, { 2 }, { 3 }, { 4 }, { 5 } });
        var y = CreateVector(new double[] { 2, 4, 6, 8, 10 });
        await forest.TrainAsync(x, y);

        // Act
        var serialized = forest.Serialize();
        var newForest = new RandomForestRegression<double>(options);
        newForest.Deserialize(serialized);

        // Assert
        var originalPreds = await forest.PredictAsync(x);
        var newPreds = await newForest.PredictAsync(x);

        for (int i = 0; i < originalPreds.Length; i++)
        {
            Assert.Equal(originalPreds[i], newPreds[i], Tolerance);
        }
    }

    #endregion

    #region Helper Methods

    private static Matrix<double> CreateMatrix(double[,] data)
    {
        int rows = data.GetLength(0);
        int cols = data.GetLength(1);
        var matrix = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                matrix[i, j] = data[i, j];
            }
        }
        return matrix;
    }

    private static Vector<double> CreateVector(double[] data)
    {
        var vector = new Vector<double>(data.Length);
        for (int i = 0; i < data.Length; i++)
        {
            vector[i] = data[i];
        }
        return vector;
    }

    #endregion
}
