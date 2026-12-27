using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.Audio.Enhancement;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Evaluation;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Finance.Portfolio;
using AiDotNet.Finance.Risk;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Optimizers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using AiDotNet.TimeSeries.AnomalyDetection;
using Moq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// The features that took a sum of squares from <c>Engine.TensorSumOfSquares</c>, each on a double input of 16 or
/// more elements and against a value computed here with a plain loop. In AiDotNet.Tensors 0.150.0 that engine op is
/// wrong for such an input on an AVX2/FMA CPU (see <see cref="TensorSumOfSquaresDoubleTests"/>); the existing tests
/// of these features all used fewer than 16 values.
/// </summary>
public class SumOfSquaresDoubleCallSiteTests
{
    private const int Count = 40;

    // Different at even and odd indices, mixed sign: the defect cancels on a series whose two halves match.
    private static double[] Series(int n, int seed)
    {
        var values = new double[n];
        for (int i = 0; i < n; i++)
        {
            values[i] = 0.01 * Math.Sin(0.9 * i + seed) + 0.002 * ((i * 7 + seed) % 5) - 0.003;
        }

        return values;
    }

    private static double Mean(IReadOnlyList<double> v) => v.Sum() / v.Count;

    private static double SumSquaredDeviations(IReadOnlyList<double> v)
    {
        double mean = Mean(v), sum = 0;
        foreach (double x in v) sum += (x - mean) * (x - mean);
        return sum;
    }

    private static void AssertClose(double expected, double actual, double relativeTolerance = 1e-9)
    {
        Assert.True(
            Math.Abs(actual - expected) <= relativeTolerance * Math.Max(Math.Abs(expected), 1e-300),
            $"expected {expected:R}, got {actual:R}");
    }

    // ---- Finance ----

    [Fact]
    public void RiskRatios_Sharpe_UsesTheSampleStandardDeviation()
    {
        var returns = Series(Count, seed: 1);
        double sampleStd = Math.Sqrt(SumSquaredDeviations(returns) / (Count - 1));

        AssertClose(Mean(returns) / sampleStd * Math.Sqrt(252), RiskRatios<double>.Sharpe(returns));
    }

    [Fact]
    public void RiskRatios_Sortino_UsesTheDownsideDeviation()
    {
        var returns = Series(Count, seed: 2);
        double downside = 0;
        foreach (double r in returns)
        {
            if (r <= 0) downside += r * r;
        }

        AssertClose(Mean(returns) / Math.Sqrt(downside / Count) * Math.Sqrt(252), RiskRatios<double>.Sortino(returns));
    }

    [Fact]
    public void KellyCriterion_FromReturns_IsMeanOverPopulationVariance()
    {
        var returns = Series(Count, seed: 3);

        AssertClose(Mean(returns) / (SumSquaredDeviations(returns) / Count), KellyCriterion<double>.FromReturns(returns));
    }

    [Fact]
    public void InformationCoefficient_Pearson_MatchesTheDefinition()
    {
        var predicted = Series(Count, seed: 4);
        var noise = Series(Count, seed: 9);
        var realized = predicted.Select((p, i) => 0.5 * p + noise[i]).ToArray();

        double meanP = Mean(predicted), meanR = Mean(realized), covariance = 0;
        for (int i = 0; i < Count; i++) covariance += (predicted[i] - meanP) * (realized[i] - meanR);
        double expected = covariance / Math.Sqrt(SumSquaredDeviations(predicted) * SumSquaredDeviations(realized));

        AssertClose(expected, InformationCoefficient<double>.Pearson(predicted, realized));
    }

    [Fact]
    public void InformationCoefficient_InformationRatio_UsesTheSampleStandardDeviation()
    {
        var ics = Series(24, seed: 5);
        double std = Math.Sqrt(SumSquaredDeviations(ics) / (ics.Length - 1));

        var (meanIc, stdIc, icir) = InformationCoefficient<double>.InformationRatio(ics);

        AssertClose(Mean(ics), meanIc);
        AssertClose(std, stdIc);
        AssertClose(Mean(ics) / std * Math.Sqrt(ics.Length), icir);
    }

    [Fact]
    public void SharpeRatioPortfolioObjective_Moments_ReturnsThePopulationVolatility()
    {
        var returns = Series(Count, seed: 6);

        var (mean, volatility) = new SharpeRatioPortfolioObjective<double>().Moments(new Vector<double>(returns));

        AssertClose(Mean(returns), mean);
        AssertClose(Math.Sqrt(SumSquaredDeviations(returns) / Count), volatility);
    }

    [Fact]
    public void BootstrapConfidenceInterval_SharpeStatistic_IsMeanOverSampleStandardDeviation()
    {
        var sample = Series(Count, seed: 7);
        double std = Math.Sqrt(SumSquaredDeviations(sample) / (Count - 1));

        AssertClose(Mean(sample) / std, BootstrapConfidenceInterval<double>.SharpeStatistic(new Vector<double>(sample)));
    }

    // ---- Optimizers ----

    [Fact]
    public void SparseEmbeddingOptimizerHelpers_SumOfSquares_MatchesALoop()
    {
        // The parameter and update norms of Adafactor, LAMB and LARS come from this.
        var values = Series(24, seed: 8);
        double all = 0, firstTwenty = 0;
        for (int i = 0; i < values.Length; i++)
        {
            all += values[i] * values[i];
            if (i < 20) firstTwenty += values[i] * values[i];
        }

        AssertClose(all, SparseEmbeddingOptimizerHelpers.SumOfSquares(new Tensor<double>((double[])values.Clone(), new[] { 24 })));
        AssertClose(firstTwenty, SparseEmbeddingOptimizerHelpers.SumOfSquares(new Tensor<double>((double[])values.Clone(), new[] { 24 }), 20));
    }

    [Fact]
    public void Optimizer_R2OnlyDataSetStats_MatchTheDefinition()
    {
        // The R^2 every optimizer reports for the data sets it does not score in full (FitDetector reads it).
        var x = new Matrix<double>(Count, 1);
        var y = new Vector<double>(Count);
        var wobble = Series(Count, seed: 10);
        for (int i = 0; i < Count; i++)
        {
            x[i, 0] = i / 10.0;
            y[i] = 2.0 * x[i, 0] + 1.0 + 40.0 * wobble[i];
        }

        var model = new MultipleRegression<double>();
        model.Train(x, y);
        var predicted = model.Predict(x);

        double meanY = 0;
        for (int i = 0; i < Count; i++) meanY += y[i];
        meanY /= Count;
        double ssRes = 0, ssTot = 0;
        for (int i = 0; i < Count; i++)
        {
            ssRes += (y[i] - predicted[i]) * (y[i] - predicted[i]);
            ssTot += (y[i] - meanY) * (y[i] - meanY);
        }

        var optimizer = new AdamOptimizer<double, Matrix<double>, Vector<double>>(null);
        var method = typeof(OptimizerBase<double, Matrix<double>, Vector<double>>).GetMethod(
            "CalculateR2OnlyStatsForOptimizer", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("OptimizerBase.CalculateR2OnlyStatsForOptimizer was not found.");
        var stats = Assert.IsType<DataSetStats<double, Matrix<double>, Vector<double>>>(
            method.Invoke(optimizer, new object[] { model, x, y, PredictionType.Regression }));

        Assert.InRange(1.0 - ssRes / ssTot, 0.5, 0.999);   // a real fit with a real residual
        AssertClose(1.0 - ssRes / ssTot, stats.PredictionStats.R2);
    }

    // ---- Neural networks ----

    [Fact]
    public void SyntheticTabularGenerator_ScaledL2Norm_IsTheEuclideanNorm()
    {
        // The norm behind the generators' gradient clipping and column standard deviations.
        var values = Series(Count, seed: 11);
        double sumSquares = 0;
        foreach (double v in values) sumSquares += v * v;

        double norm = SyntheticTabularGeneratorBase<double>.ScaledL2Norm(new Tensor<double>((double[])values.Clone(), new[] { Count }));

        AssertClose(Math.Sqrt(sumSquares), norm);
    }

    [Fact]
    public void EmbeddingLayer_AuxiliaryLoss_IsHalfTheMeanSquaredWeight()
    {
        var layer = new EmbeddingLayer<double>(8, 5) { UseAuxiliaryLoss = true, AuxiliaryLossWeight = 1.0 };
        var weights = layer.GetParameters();
        Assert.Equal(40, weights.Length);
        double sumSquares = 0;
        for (int i = 0; i < weights.Length; i++) sumSquares += weights[i] * weights[i];
        Assert.True(sumSquares > 0);

        AssertClose(sumSquares / (2.0 * weights.Length), layer.ComputeAuxiliaryLoss());
    }

    // ---- Anomaly detection ----

    [Fact]
    public void SeasonalHybridEsd_FallbackResidualDeviation_IsTheRootMeanSquare()
    {
        // Season 4, flat at 0 except the first phase: more than half the residuals sit at their median, so the MAD is
        // 0 and the scores fall back to |r - median(r)| / rms(r - median(r)), whose mean square is exactly 1. (This
        // test used to spell out residuals from the detector's former decomposition - an overall mean and plain phase
        // means in place of STL - which S-H-ESD does not use; the root-mean-square identity is what the fallback
        // guarantees under any decomposition.)
        double[] firstPhase = { 1, 2, 3, 4, 5, 6, 7, 8, 3, 1 };
        var series = new Matrix<double>(Count, 1);
        for (int k = 0; k < firstPhase.Length; k++) series[4 * k, 0] = firstPhase[k];

        var detector = new SeasonalHybridESDDetector<double>(seasonLength: 4);
        detector.Fit(series);
        var scores = detector.ScoreAnomalies(series);

        Assert.Equal(Count, scores.Length);
        double meanSquare = 0;
        for (int i = 0; i < Count; i++) meanSquare += scores[i] * scores[i] / Count;
        Assert.True(scores.ToArray().Any(s => s > 0), "every score is 0: the fallback scale was not used");
        Assert.Equal(1.0, meanSquare, 9);
    }

    // ---- Training ----

    [Fact]
    public void FusedTrainingSession_AnyGradientNonZero_SeesASparseDoubleGradientAtOddIndices()
    {
        // A sparse gradient takes the reduction path, not the host scan. Its non-zero elements sit at odd flat indices
        // only, which the faulty double kernel of AiDotNet.Tensors 0.150.0 drops.
        var rows = new List<int>();
        var columns = new List<int>();
        var values = new List<double>();
        for (int r = 0; r < 4; r++)
        {
            for (int c = 1; c < 8; c += 2)
            {
                rows.Add(r);
                columns.Add(c);
                values.Add(0.25 + r + c);
            }
        }

        var gradient = new SparseTensor<double>(4, 8, rows.ToArray(), columns.ToArray(), values.ToArray());
        var gradients = new Dictionary<Tensor<double>, Tensor<double>> { [new Tensor<double>(new[] { 4, 8 })] = gradient };
        var method = typeof(AiDotNet.Training.FusedTrainingSession<double>).GetMethod(
            "AnyGradientNonZero", BindingFlags.Static | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("FusedTrainingSession.AnyGradientNonZero was not found.");

        Assert.True(Assert.IsType<bool>(method.Invoke(null, new object[] { gradients.Values })));
    }

#if NET5_0_OR_GREATER
    // ---- Half: the sum of squares passes Half.MaxValue (65504) while every statistic built on it fits ----

    private const double HalfTolerance = 1e-2;

    // 40 values of 50..350: a sum of squared deviations near 2e5 and a standard deviation near 70.
    private static double[] LargeSeries(int n, int seed)
    {
        var values = new double[n];
        for (int i = 0; i < n; i++)
        {
            values[i] = (double)(Half)(200.0 + 150.0 * Math.Sin(0.9 * i + seed));
        }

        return values;
    }

    private static Half[] ToHalf(IEnumerable<double> values) => values.Select(v => (Half)v).ToArray();

    [Fact]
    public void RiskRatios_Sharpe_Half_SurvivesASumOfSquaresPastHalfMaxValue()
    {
        var returns = LargeSeries(Count, seed: 1);
        Assert.True(SumSquaredDeviations(returns) > (double)Half.MaxValue);
        double expected = Mean(returns) / Math.Sqrt(SumSquaredDeviations(returns) / (Count - 1)) * Math.Sqrt(252);

        AssertClose(expected, (double)RiskRatios<Half>.Sharpe(ToHalf(returns)), HalfTolerance);
    }

    [Fact]
    public void RiskRatios_Sortino_Half_SurvivesASumOfSquaresPastHalfMaxValue()
    {
        var returns = LargeSeries(Count, seed: 2).Select(r => (double)(Half)(r - 250.0)).ToArray();
        double downside = 0;
        foreach (double r in returns)
        {
            if (r <= 0) downside += r * r;
        }

        Assert.True(downside > (double)Half.MaxValue);
        double expected = Mean(returns) / Math.Sqrt(downside / Count) * Math.Sqrt(252);

        AssertClose(expected, (double)RiskRatios<Half>.Sortino(ToHalf(returns)), HalfTolerance);
    }

    [Fact]
    public void KellyCriterion_FromReturns_Half_SurvivesASumOfSquaresPastHalfMaxValue()
    {
        var returns = LargeSeries(Count, seed: 3);

        AssertClose(Mean(returns) / (SumSquaredDeviations(returns) / Count),
            (double)KellyCriterion<Half>.FromReturns(ToHalf(returns)), HalfTolerance);
    }

    [Fact]
    public void SharpeRatioPortfolioObjective_Moments_Half_SurvivesASumOfSquaresPastHalfMaxValue()
    {
        var returns = LargeSeries(Count, seed: 6);

        var (_, volatility) = new SharpeRatioPortfolioObjective<Half>().Moments(new Vector<Half>(ToHalf(returns)));

        AssertClose(Math.Sqrt(SumSquaredDeviations(returns) / Count), (double)volatility, HalfTolerance);
    }

    [Fact]
    public void BootstrapConfidenceInterval_SharpeStatistic_Half_SurvivesASumOfSquaresPastHalfMaxValue()
    {
        var sample = LargeSeries(Count, seed: 7);
        double std = Math.Sqrt(SumSquaredDeviations(sample) / (Count - 1));

        AssertClose(Mean(sample) / std,
            (double)BootstrapConfidenceInterval<Half>.SharpeStatistic(new Vector<Half>(ToHalf(sample))), HalfTolerance);
    }

    [Fact]
    public void InformationCoefficient_InformationRatio_Half_SurvivesASumOfSquaresPastHalfMaxValue()
    {
        var ics = LargeSeries(Count, seed: 5);
        double std = Math.Sqrt(SumSquaredDeviations(ics) / (Count - 1));

        var (_, stdIc, _) = InformationCoefficient<Half>.InformationRatio(ToHalf(ics));

        AssertClose(std, (double)stdIc, HalfTolerance);
    }

    [Fact]
    public void InformationCoefficient_Pearson_Half_SurvivesSumsOfSquaresPastHalfMaxValue()
    {
        var predicted = LargeSeries(Count, seed: 4);
        var noise = LargeSeries(Count, seed: 9);
        var realized = predicted.Select((p, i) => (double)(Half)(0.5 * p + 0.5 * noise[i])).ToArray();

        double meanP = Mean(predicted), meanR = Mean(realized), covariance = 0;
        for (int i = 0; i < Count; i++) covariance += (predicted[i] - meanP) * (realized[i] - meanR);
        double expected = covariance / Math.Sqrt(SumSquaredDeviations(predicted) * SumSquaredDeviations(realized));

        AssertClose(expected, (double)InformationCoefficient<Half>.Pearson(ToHalf(predicted), ToHalf(realized)), HalfTolerance);
    }

    [Fact]
    public void InformationCoefficient_Spearman_Half_OfTwoHundredValues_IsTheRankCorrelation()
    {
        // The ranks of 200 values reach 200 and their squared deviations sum to about 6.7e5, past Half.MaxValue.
        // y = x on all but the first ten, which are reversed among themselves.
        const int n = 200;
        var x = Enumerable.Range(0, n).Select(i => (double)i).ToArray();
        var y = (double[])x.Clone();
        Array.Reverse(y, 0, 10);

        double sumD2 = 0;
        for (int i = 0; i < n; i++) sumD2 += (x[i] - y[i]) * (x[i] - y[i]);
        double expected = 1.0 - 6.0 * sumD2 / (n * ((double)n * n - 1));   // no ties

        AssertClose(expected, (double)InformationCoefficient<Half>.Spearman(ToHalf(x), ToHalf(y)), HalfTolerance);
    }

    [Fact]
    public void EmbeddingLayer_AuxiliaryLoss_Half_SurvivesASumOfSquaresPastHalfMaxValue()
    {
        var layer = new EmbeddingLayer<Half>(8, 5) { UseAuxiliaryLoss = true, AuxiliaryLossWeight = (Half)1.0 };
        var weights = new Half[40];
        double sumSquares = 0;
        for (int i = 0; i < weights.Length; i++)
        {
            weights[i] = (Half)(100.0 + i);
            sumSquares += (double)weights[i] * (double)weights[i];
        }

        layer.SetParameters(new Vector<Half>(weights));
        Assert.True(sumSquares > (double)Half.MaxValue);

        AssertClose(sumSquares / (2.0 * weights.Length), (double)layer.ComputeAuxiliaryLoss(), HalfTolerance);
    }

    [Fact]
    public void SeasonalHybridEsd_FallbackResidualDeviation_Half_SurvivesASumOfSquaresPastHalfMaxValue()
    {
        // The double test's series scaled by 100: residual sum of squares past Half.MaxValue. The scores are scale
        // free, so they equal the double detector's on the unscaled series (to Half's precision), and their mean
        // square is 1. (Formerly checked against residuals of the detector's former decomposition; see the double
        // test.)
        double[] firstPhase = { 1, 2, 3, 4, 5, 6, 7, 8, 3, 1 };
        var series = new Matrix<Half>(Count, 1);
        var unscaled = new Matrix<double>(Count, 1);
        for (int k = 0; k < firstPhase.Length; k++)
        {
            series[4 * k, 0] = (Half)(100.0 * firstPhase[k]);
            unscaled[4 * k, 0] = firstPhase[k];
        }

        var detector = new SeasonalHybridESDDetector<Half>(seasonLength: 4);
        detector.Fit(series);
        var scores = detector.ScoreAnomalies(series);
        var reference = new SeasonalHybridESDDetector<double>(seasonLength: 4);
        reference.Fit(unscaled);
        var expectedScores = reference.ScoreAnomalies(unscaled);

        Assert.Equal(Count, scores.Length);
        for (int i = 0; i < Count; i++)
        {
            double expected = expectedScores[i];
            Assert.True(Math.Abs((double)scores[i] - expected) <= HalfTolerance * Math.Max(expected, 1.0),
                $"score {i}: expected {expected:R}, got {(double)scores[i]:R}");
        }
    }

    // ---- Half model sites ----
    //
    // The model sites below are private members of networks whose constructors build full layer stacks. They are
    // reached on an uninitialized instance whose NumOps field is set by hand: every member under test reads only
    // NumOps and the Engine property (AiDotNetEngine.Current), so nothing else of the instance is touched.

    private static TModel UninitializedHalfNetwork<TModel>() where TModel : NeuralNetworkBase<Half>
    {
        var model = (TModel)RuntimeHelpers.GetUninitializedObject(typeof(TModel));
        GC.SuppressFinalize(model);
        var numOps = typeof(NeuralNetworkBase<Half>).GetField("NumOps", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("NeuralNetworkBase.NumOps was not found.");
        numOps.SetValue(model, AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<Half>());
        return model;
    }

    private static object? InvokePrivate(object target, string name, params object[] arguments)
    {
        var method = target.GetType().GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"{target.GetType().Name}.{name} was not found.");
        return method.Invoke(target, arguments);
    }

    // Errors of about 100 at 40 points: each squared error (up to 1.44e4) fits Half, their sum (about 4e5) does not.
    private static (Tensor<Half> Predictions, Tensor<Half> Actuals, double Mse, double Mae) LargeErrors(int n)
    {
        var predictions = new Half[n];
        var actuals = new Half[n];
        double sumSquared = 0, sumAbsolute = 0;
        for (int i = 0; i < n; i++)
        {
            actuals[i] = (Half)(50.0 + i);
            predictions[i] = (Half)((double)actuals[i] + 100.0 + 20.0 * Math.Sin(0.9 * i));
            double error = (double)predictions[i] - (double)actuals[i];
            sumSquared += error * error;
            sumAbsolute += Math.Abs(error);
        }

        Assert.True(sumSquared > (double)Half.MaxValue);
        return (new Tensor<Half>(predictions, new[] { n }), new Tensor<Half>(actuals, new[] { n }), sumSquared / n, sumAbsolute / n);
    }

    [Fact]
    public void FinancialModelBase_Evaluate_Half_ReportsAFiniteMseWhereTheSumPassesHalfMaxValue()
    {
        // TFT.Evaluate is the plain FinancialModelBase error path: MeanSquaredAndAbsoluteError, then RMSE.
        var (predictions, actuals, mse, mae) = LargeErrors(Count);
        var model = UninitializedHalfNetwork<AiDotNet.Finance.Forecasting.Transformers.TFT<Half>>();

        var metrics = model.Evaluate(predictions, actuals);

        AssertClose(mse, (double)metrics["MSE"], HalfTolerance);
        AssertClose(mae, (double)metrics["MAE"], HalfTolerance);
        AssertClose(Math.Sqrt(mse), (double)metrics["RMSE"], HalfTolerance);
    }

    [Fact]
    public void MultiTaskEvaluationHarness_EvaluateForecasting_Half_ReportsAFiniteMse()
    {
        var (predictions, actuals, mse, mae) = LargeErrors(Count);
        var model = new Mock<ITimeSeriesFoundationModel<Half>>();
        model.Setup(m => m.Forecast(It.IsAny<Tensor<Half>>(), It.IsAny<double[]>())).Returns(predictions);

        var metrics = new MultiTaskEvaluationHarness<Half>().EvaluateForecasting(
            model.Object, new[] { (new Tensor<Half>(new[] { Count }), actuals) });

        AssertClose(mse, (double)metrics["MSE"], HalfTolerance);
        AssertClose(mae, (double)metrics["MAE"], HalfTolerance);
        AssertClose(Math.Sqrt(mse), (double)metrics["RMSE"], HalfTolerance);
    }

    [Fact]
    public void Optimizer_R2OnlyDataSetStats_Half_IsFiniteWhereBothSumsPassHalfMaxValue()
    {
        // Residuals up to 80 and a spread near 150 over 40 rows: both sums of squares pass Half.MaxValue.
        var x = new Matrix<Half>(Count, 1);
        var y = new Half[Count];
        var predicted = new Half[Count];
        for (int i = 0; i < Count; i++)
        {
            x[i, 0] = (Half)i;
            y[i] = (Half)(200.0 + 150.0 * Math.Sin(0.9 * i));
            predicted[i] = (Half)((double)y[i] + 80.0 * Math.Cos(1.3 * i));
        }

        double meanY = y.Average(v => (double)v), ssRes = 0, ssTot = 0;
        for (int i = 0; i < Count; i++)
        {
            ssRes += ((double)y[i] - (double)predicted[i]) * ((double)y[i] - (double)predicted[i]);
            ssTot += ((double)y[i] - meanY) * ((double)y[i] - meanY);
        }

        Assert.True(ssRes > (double)Half.MaxValue && ssTot > (double)Half.MaxValue);

        var model = new Mock<IFullModel<Half, Matrix<Half>, Vector<Half>>>();
        model.Setup(m => m.Predict(It.IsAny<Matrix<Half>>())).Returns(new Vector<Half>(predicted));
        var optimizer = new AdamOptimizer<Half, Matrix<Half>, Vector<Half>>(null);
        var method = typeof(OptimizerBase<Half, Matrix<Half>, Vector<Half>>).GetMethod(
            "CalculateR2OnlyStatsForOptimizer", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("OptimizerBase.CalculateR2OnlyStatsForOptimizer was not found.");
        var stats = Assert.IsType<DataSetStats<Half, Matrix<Half>, Vector<Half>>>(
            method.Invoke(optimizer, new object[] { model.Object, x, new Vector<Half>(y), PredictionType.Regression }));

        AssertClose(1.0 - ssRes / ssTot, (double)stats.PredictionStats.R2, HalfTolerance);
    }

    [Fact]
    public void Optimizer_R2OnlyDataSetStats_Half_UsesAFiniteMeanWhereTheTargetSumPassesHalfMaxValue()
    {
        // 128 targets alternating 1000 and 1002 sum to 128128, past Half.MaxValue, with a mean of 1001. Predictions 32
        // above them give ssRes = 128 * 1024 and ssTot = 128, so R^2 = -1023; an infinite mean reported exactly 1.
        const int n = 128;
        var x = new Matrix<Half>(n, 1);
        var y = new Half[n];
        var predicted = new Half[n];
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = (Half)i;
            y[i] = (Half)(1000.0 + 2 * (i % 2));
            predicted[i] = (Half)((double)y[i] + 32.0);
        }

        var model = new Mock<IFullModel<Half, Matrix<Half>, Vector<Half>>>();
        model.Setup(m => m.Predict(It.IsAny<Matrix<Half>>())).Returns(new Vector<Half>(predicted));
        var optimizer = new AdamOptimizer<Half, Matrix<Half>, Vector<Half>>(null);
        var method = typeof(OptimizerBase<Half, Matrix<Half>, Vector<Half>>).GetMethod(
            "CalculateR2OnlyStatsForOptimizer", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("OptimizerBase.CalculateR2OnlyStatsForOptimizer was not found.");
        var stats = Assert.IsType<DataSetStats<Half, Matrix<Half>, Vector<Half>>>(
            method.Invoke(optimizer, new object[] { model.Object, x, new Vector<Half>(y), PredictionType.Regression }));

        AssertClose(-1023.0, (double)stats.PredictionStats.R2, HalfTolerance);
    }

    [Fact]
    public void TFGridNet_Rms_Half_IsFiniteWhereTheSumOfSquaresPassesHalfMaxValue()
    {
        // A spectrogram-sized input of magnitudes near 50: sum of squares about 1e7, RMS about 50.
        const int n = 4000;
        var values = Enumerable.Range(0, n).Select(i => (Half)(50.0 + 10.0 * Math.Sin(0.37 * i))).ToArray();
        double expected = Math.Sqrt(values.Sum(v => (double)v * (double)v) / n);
        var model = UninitializedHalfNetwork<TFGridNet<Half>>();

        var rms = Assert.IsType<Tensor<Half>>(InvokePrivate(model, "RootMeanSquares", new Tensor<Half>(values, new[] { n }), 1));

        AssertClose(expected, (double)Assert.Single(rms.ToArray()), HalfTolerance);
    }

    [Fact]
    public void MGTSD_InstanceStats_Half_GiveAFiniteStd()
    {
        var series = LargeSeries(Count, seed: 12);
        double expectedStd = Math.Sqrt(SumSquaredDeviations(series) / Count + 1e-5);
        var model = UninitializedHalfNetwork<MGTSD<Half>>();

        var (mean, std) = Assert.IsType<ValueTuple<Half, Half>>(
            InvokePrivate(model, "ComputeInstanceStats", new Tensor<Half>(ToHalf(series), new[] { Count })));

        AssertClose(Mean(series), (double)mean, HalfTolerance);
        AssertClose(expectedStd, (double)std, HalfTolerance);
    }

    [Fact]
    public void NonStationaryTransformer_Stationarization_Half_NormalizesWithAFiniteStd()
    {
        var series = LargeSeries(Count, seed: 13);
        var model = UninitializedHalfNetwork<NonStationaryTransformer<Half>>();

        var normalized = Assert.IsAssignableFrom<Tensor<Half>>(InvokePrivate(
            model, "ApplySeriesStationarization", new Tensor<Half>(ToHalf(series), new[] { Count }), true));

        AssertNormalized(series, normalized);
    }

    [Fact]
    public void TSMixer_RevIN_Half_NormalizesWithAFiniteStd()
    {
        var series = LargeSeries(Count, seed: 14);
        var model = UninitializedHalfNetwork<TSMixer<Half>>();

        var normalized = Assert.IsAssignableFrom<Tensor<Half>>(InvokePrivate(
            model, "ApplyRevIN", new Tensor<Half>(ToHalf(series), new[] { Count }), true));

        AssertNormalized(series, normalized);
    }

    // (x - mean) / (population std + 1e-5), the stationarization both models apply. An infinite std made it all zeros.
    private static void AssertNormalized(double[] series, Tensor<Half> normalized)
    {
        double mean = Mean(series);
        double std = Math.Sqrt(SumSquaredDeviations(series) / series.Length) + 1e-5;
        var actual = normalized.ToArray();
        Assert.Equal(series.Length, actual.Length);
        for (int i = 0; i < series.Length; i++)
        {
            double expected = (series[i] - mean) / std;
            Assert.True(Math.Abs((double)actual[i] - expected) <= HalfTolerance * Math.Max(Math.Abs(expected), 1.0),
                $"element {i}: expected {expected:R}, got {(double)actual[i]:R}");
        }
    }

    // ---- Half error sums written by hand in src/Finance and src/TimeSeries ----

    private static TModel UninitializedHalfTimeSeries<TModel>() where TModel : AiDotNet.TimeSeries.TimeSeriesModelBase<Half>
    {
        var model = (TModel)RuntimeHelpers.GetUninitializedObject(typeof(TModel));
        GC.SuppressFinalize(model);
        var numOps = typeof(AiDotNet.TimeSeries.TimeSeriesModelBase<Half>).GetProperty(
            "NumOps", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("TimeSeriesModelBase.NumOps was not found.");
        numOps.SetValue(model, AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<Half>());
        return model;
    }

    private static FieldInfo PrivateField(object target, string name)
    {
        for (Type? type = target.GetType(); type is not null; type = type.BaseType)
        {
            var field = type.GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.DeclaredOnly);
            if (field is not null)
            {
                return field;
            }
        }

        throw new InvalidOperationException($"{target.GetType().Name}.{name} was not found.");
    }

    private static void SetPrivate(object target, string name, object value) => PrivateField(target, name).SetValue(target, value);

    private static TValue GetPrivate<TValue>(object target, string name)
        => PrivateField(target, name).GetValue(target) is TValue value
            ? value
            : throw new InvalidOperationException($"{target.GetType().Name}.{name} is not a {typeof(TValue).Name}.");

    // A private or protected member declared on declaringType, chosen by the arguments' exact types.
    private static object? InvokeDeclared(Type declaringType, object target, string name, params object[] arguments)
    {
        var method = declaringType.GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic, null,
            arguments.Select(a => a.GetType()).ToArray(), null)
            ?? throw new InvalidOperationException($"{declaringType.Name}.{name} was not found.");
        return method.Invoke(target, arguments);
    }

    // 150 + 80 sin(.): every square (at most 230^2 = 52900) fits Half, a sum of 40 of them (about 1e6) does not.
    private static double[] ModerateSeries(int n, int seed)
        => Enumerable.Range(0, n).Select(i => (double)(Half)(150.0 + 80.0 * Math.Sin(0.9 * i + seed))).ToArray();

    private static void AssertErrorMetrics(double sumSquared, double sumAbsolute, int n, IReadOnlyDictionary<string, Half> metrics)
    {
        AssertClose(sumSquared / n, (double)metrics["MSE"], HalfTolerance);
        AssertClose(sumAbsolute / n, (double)metrics["MAE"], HalfTolerance);
        AssertClose(Math.Sqrt(sumSquared / n), (double)metrics["RMSE"], HalfTolerance);
    }

    [Fact]
    public void Chronos_Evaluate_Half_ReportsAFiniteMseWhereTheSumPassesHalfMaxValue()
    {
        var (predictions, actuals, mse, mae) = LargeErrors(Count);

        var metrics = UninitializedHalfNetwork<Chronos<Half>>().Evaluate(predictions, actuals);

        AssertErrorMetrics(mse * Count, mae * Count, Count, metrics);
    }

    // Targets 150 below the model's own forecast: each squared error (about 2.3e4) fits Half, their sum does not.
    private static void AssertEvaluateAgainstOffsetTargets(
        Tensor<Half> forecast, Func<Tensor<Half>, Dictionary<string, Half>> evaluate)
    {
        var values = forecast.ToArray();
        Assert.All(values, v => Assert.False(Half.IsNaN(v) || Half.IsInfinity(v), "the forecast is not finite"));
        var targets = new Half[values.Length];
        double sumSquared = 0, sumAbsolute = 0;
        for (int i = 0; i < values.Length; i++)
        {
            targets[i] = (Half)((double)values[i] - 150.0 - 5.0 * Math.Sin(i));
            double error = (double)values[i] - (double)targets[i];
            sumSquared += error * error;
            sumAbsolute += Math.Abs(error);
        }

        Assert.True(sumSquared > (double)Half.MaxValue);
        AssertErrorMetrics(sumSquared, sumAbsolute, values.Length, evaluate(new Tensor<Half>(targets, forecast.Shape.ToArray())));
    }

    [Fact]
    public void Autoformer_Evaluate_Half_ReportsAFiniteMseWhereTheSumPassesHalfMaxValue()
    {
        var options = new AiDotNet.Models.Options.AutoformerOptions<Half>
        {
            LookbackWindow = 24, LabelLength = 12, ForecastHorizon = 6, EmbeddingDim = 16, FeedForwardDim = 32,
            NumEncoderLayers = 1, NumDecoderLayers = 1, NumAttentionHeads = 2, MovingAverageKernel = 5, DropoutRate = 0.0,
            Seed = 3,
        };
        var model = new Autoformer<Half>(new NeuralNetworkArchitecture<Half>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1), options);
        var window = new Tensor<Half>(new[] { 1, 24, 1 });
        for (int t = 0; t < 24; t++) window[0, t, 0] = (Half)(Math.Sin(t * 0.8) + 0.05 * t);

        AssertEvaluateAgainstOffsetTargets(model.Forecast(window), targets => model.Evaluate(window, targets));
        // Fewer targets than predictions is an error, not metrics over the paired prefix.
        Assert.Throws<IndexOutOfRangeException>(() => model.Evaluate(window, new Tensor<Half>(new[] { 1 })));
    }

    [Fact]
    public void Informer_Evaluate_Half_ReportsAFiniteMseWhereTheSumPassesHalfMaxValue()
    {
        var options = new AiDotNet.Models.Options.InformerOptions<Half>
        {
            LookbackWindow = 16, LabelLength = 8, ForecastHorizon = 4, EmbeddingDim = 16, FeedForwardDim = 32,
            NumEncoderLayers = 2, NumDecoderLayers = 1, NumAttentionHeads = 2, SamplingFactor = 2, DropoutRate = 0.0,
            Seed = 3,
        };
        var model = new Informer<Half>(new NeuralNetworkArchitecture<Half>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1), options);
        var window = new Tensor<Half>(new[] { 1, 16, 1 });
        for (int t = 0; t < 16; t++) window[0, t, 0] = (Half)Math.Sin(t * 0.7);

        AssertEvaluateAgainstOffsetTargets(model.Forecast(window), targets => model.Evaluate(window, targets));
        Assert.Throws<IndexOutOfRangeException>(() => model.Evaluate(window, new Tensor<Half>(new[] { 1 })));
    }

    [Fact]
    public void MultiTaskEvaluationHarness_EvaluateImputation_Half_ReportsAFiniteMse()
    {
        var (imputed, original, mse, _) = LargeErrors(Count);
        var model = new Mock<ITimeSeriesFoundationModel<Half>>();
        model.Setup(m => m.SupportedTasks).Returns(new[] { TimeSeriesFoundationModelTask.Imputation });
        model.Setup(m => m.Impute(It.IsAny<Tensor<Half>>(), It.IsAny<Tensor<Half>>())).Returns(imputed);
        var mask = new Tensor<Half>(new[] { Count }); // all zero: every position was masked

        var metrics = new MultiTaskEvaluationHarness<Half>().EvaluateImputation(model.Object, new[] { original }, new[] { mask });

        AssertClose(mse, (double)metrics["MSE"], HalfTolerance);
        AssertClose(Math.Sqrt(mse), (double)metrics["RMSE"], HalfTolerance);
        Assert.Equal((double)Count, (double)metrics["NumMaskedPoints"]);
    }

    // 800 forecast errors near 100 and a naive history whose 799 steps are near 100: both absolute sums pass Half.MaxValue.
    private const int GiftHorizon = 800;

    private static Half[] NaiveHistory()
        => Enumerable.Range(0, GiftHorizon).Select(i => (Half)(i % 2 == 0 ? 0.0 : 100.0 + 10.0 * Math.Sin(i))).ToArray();

    private static double NaiveMae(Half[] history)
    {
        double sum = 0;
        for (int i = 1; i < history.Length; i++) sum += Math.Abs((double)history[i] - (double)history[i - 1]);
        Assert.True(sum > (double)Half.MaxValue);
        return sum / (history.Length - 1);
    }

    // Sum over the horizon of the pinball loss of error = actual - predicted at level q, and sum |actual|.
    private static (double Loss, double AbsoluteTarget) PinballReference(Tensor<Half> predictions, Tensor<Half> actuals, double q)
    {
        var p = predictions.ToArray();
        var a = actuals.ToArray();
        double loss = 0, absoluteTarget = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double error = (double)a[i] - (double)p[i];
            loss += error >= 0 ? q * error : (q - 1.0) * error;
            absoluteTarget += Math.Abs((double)a[i]);
        }

        Assert.True(absoluteTarget > (double)Half.MaxValue);
        return (loss, absoluteTarget);
    }

    [Fact]
    public void GIFTEval_ComputeMASE_Half_IsFiniteWhereBothAbsoluteSumsPassHalfMaxValue()
    {
        var (predictions, actuals, _, mae) = LargeErrors(GiftHorizon);
        Assert.True(mae * GiftHorizon > (double)Half.MaxValue);
        var history = NaiveHistory();

        var mase = new GIFTEvalBenchmark<Half>().ComputeMASE(
            predictions, actuals, new Tensor<Half>(history, new[] { GiftHorizon }), seasonalPeriod: 1);

        AssertClose(mae / NaiveMae(history), (double)mase, HalfTolerance);
    }

    [Fact]
    public void GIFTEval_ComputeQuantileLossAndCRPS_Half_AreFiniteWhereTheSumsPassHalfMaxValue()
    {
        var (predictions, actuals, _, _) = LargeErrors(GiftHorizon);
        var (loss, absoluteTarget) = PinballReference(predictions, actuals, 0.5);
        var benchmark = new GIFTEvalBenchmark<Half>();

        AssertClose(loss / GiftHorizon, (double)benchmark.ComputeQuantileLoss(predictions, actuals, 0.5), HalfTolerance);
        AssertClose(2.0 * loss / absoluteTarget,
            (double)benchmark.ComputeCRPS(new Dictionary<double, Tensor<Half>> { [0.5] = predictions }, actuals), HalfTolerance);
    }

    [Fact]
    public void GIFTEval_RunBenchmark_Half_ScoresTheSeriesWhereItsSumsPassHalfMaxValue()
    {
        var (predictions, actuals, _, mae) = LargeErrors(GiftHorizon);
        var (loss, absoluteTarget) = PinballReference(predictions, actuals, 0.5);
        var history = NaiveHistory();
        var series = new Tensor<Half>(history.Concat(actuals.ToArray()).ToArray(), new[] { 2 * GiftHorizon });
        var model = new Mock<ITimeSeriesFoundationModel<Half>>();
        model.Setup(m => m.Forecast(It.IsAny<Tensor<Half>>(), It.IsAny<double[]>())).Returns(predictions);

        var results = new GIFTEvalBenchmark<Half>().RunBenchmark(
            model.Object, new[] { series }, new[] { GiftHorizon }, new[] { 1 }, new[] { 0.5 });

        Assert.Equal(1.0, (double)results["NumCRPSEvaluated"]);
        AssertClose(2.0 * loss / absoluteTarget, (double)results["CRPS"], HalfTolerance);
        AssertClose(mae / NaiveMae(history), (double)results["MASE"], HalfTolerance);
    }

    [Fact]
    public void TimeSeriesModelBase_CalculateErrorMetrics_Half_ReportsAFiniteMse()
    {
        var (predictions, actuals, mse, mae) = LargeErrors(Count);
        var p = predictions.ToArray();
        var a = actuals.ToArray();
        double mape = 100.0 * Enumerable.Range(0, Count).Average(i => Math.Abs((double)p[i] - (double)a[i]) / Math.Abs((double)a[i]));
        var model = UninitializedHalfTimeSeries<AiDotNet.TimeSeries.ARIMAModel<Half>>();

        var metrics = Assert.IsType<Dictionary<string, Half>>(InvokeDeclared(
            typeof(AiDotNet.TimeSeries.TimeSeriesModelBase<Half>), model, "CalculateErrorMetrics",
            new Vector<Half>(p), new Vector<Half>(a)));

        AssertErrorMetrics(mse * Count, mae * Count, Count, metrics);
        AssertClose(mape, (double)metrics["MAPE"], HalfTolerance);
    }

    // Absolute residuals near 200 with a spread near 150: the sum of squared deviations (about 4.5e5) passes Half.MaxValue.
    private static void AssertAbsoluteResidualStatistics(double[] absoluteResiduals, object model)
    {
        double mean = Mean(absoluteResiduals);
        double std = Math.Sqrt(SumSquaredDeviations(absoluteResiduals) / absoluteResiduals.Length);
        Assert.True(SumSquaredDeviations(absoluteResiduals) > (double)Half.MaxValue);
        AssertClose(mean, (double)GetPrivate<Half>(model, "_residualMean"), HalfTolerance);
        AssertClose(std, (double)GetPrivate<Half>(model, "_residualStdDev"), HalfTolerance);
        Assert.False(Half.IsInfinity(GetPrivate<Half>(model, "_anomalyThreshold")));
    }

    [Fact]
    public void ARIMA_AnomalyThreshold_Half_HasAFiniteResidualStd()
    {
        var residuals = LargeSeries(Count, seed: 21);
        var model = UninitializedHalfTimeSeries<AiDotNet.TimeSeries.ARIMAModel<Half>>();
        SetPrivate(model, "_arimaOptions", new AiDotNet.Models.Options.ARIMAOptions<Half>());

        InvokeDeclared(typeof(AiDotNet.TimeSeries.ARIMAModel<Half>), model, "ComputeAnomalyThreshold",
            new Vector<Half>(ToHalf(residuals)));

        AssertAbsoluteResidualStatistics(residuals, model);
    }

    // A Prophet whose fit is fixed, so the anomaly statistics see known residuals.
    private sealed class FixedFitProphet : AiDotNet.TimeSeries.ProphetModel<Half, Matrix<Half>, Vector<Half>>
    {
        public FixedFitProphet() : base(null)
        {
        }

        public Vector<Half> Fitted { get; set; } = new Vector<Half>(0);

        public override Vector<Half> Predict(Matrix<Half> input) => Fitted;
    }

    [Fact]
    public void Prophet_AnomalyThreshold_Half_HasAFiniteResidualStd()
    {
        var observed = LargeSeries(Count, seed: 22);
        var model = UninitializedHalfTimeSeries<FixedFitProphet>();
        model.Fitted = new Vector<Half>(Count);
        SetPrivate(model, "_prophetOptions", new AiDotNet.Models.Options.ProphetOptions<Half, Matrix<Half>, Vector<Half>>());

        InvokeDeclared(typeof(AiDotNet.TimeSeries.ProphetModel<Half, Matrix<Half>, Vector<Half>>), model,
            "ComputeAnomalyThresholdFromTraining", new Matrix<Half>(Count, 1), new Vector<Half>(ToHalf(observed)));

        AssertAbsoluteResidualStatistics(observed, model);
    }

    [Fact]
    public void MA_NoiseVariance_Half_IsFiniteWhereTheSumOfSquaresPassesHalfMaxValue()
    {
        // The noise variance used to come from EstimateNoiseVariance, a Half sum of squared residuals. Training now
        // fits by exact likelihood and sums the innovations in double; the property is checked on training itself:
        // on a series whose squared innovations sum past Half.MaxValue, Half must report the variance double does.
        var y = ModerateSeries(Count, seed: 23);
        var options = new AiDotNet.Models.Options.MAModelOptions<Half> { MAOrder = 1, Trend = AiDotNet.Enums.AutoRegressiveTrend.None };
        var half = new AiDotNet.TimeSeries.MAModel<Half>(options);
        var reference = new AiDotNet.TimeSeries.MAModel<double>(
            new AiDotNet.Models.Options.MAModelOptions<double> { MAOrder = 1, Trend = AiDotNet.Enums.AutoRegressiveTrend.None });

        half.Train(new Matrix<Half>(Count, 1), new Vector<Half>(ToHalf(y)));
        reference.Train(new Matrix<double>(Count, 1), new Vector<double>(y));

        double expected = Convert.ToDouble(reference.GetModelMetadata().AdditionalInfo["NoiseVariance"]);
        Assert.True(expected * Count > (double)Half.MaxValue, "the series must push the sum of squares past Half.MaxValue");
        double variance = Convert.ToDouble(half.GetModelMetadata().AdditionalInfo["NoiseVariance"]);
        Assert.True(!double.IsInfinity(variance) && !double.IsNaN(variance), $"Half noise variance {variance} is not finite");
        AssertClose(expected, variance, HalfTolerance);
    }

    [Fact]
    public void BSTS_Training_Half_EstimatesTheVariancesItEstimatesInDouble()
    {
        // The model used to estimate its variances from sums of squared smoothed-state steps (UpdateModelParameters),
        // which passed Half.MaxValue on this series. It now estimates them by maximising the Kalman filter's
        // likelihood, so the property is checked on training itself: the same series, with a level stepping by about
        // 100 and observations about 100 above it, must give in Half the variances it gives in double.
        var y = new Half[Count];
        double levelSum = 0, observationSum = 0;
        double previous = 0;
        for (int t = 0; t < Count; t++)
        {
            double level = (double)(Half)((t % 2 == 0 ? 0.0 : 100.0) + 5.0 * Math.Sin(t));
            y[t] = (Half)(level + 100.0 + 10.0 * Math.Sin(1.3 * t));
            double error = (double)y[t] - level;
            observationSum += error * error;
            if (t > 0) levelSum += (level - previous) * (level - previous);
            previous = level;
        }

        Assert.True(levelSum > (double)Half.MaxValue && observationSum > (double)Half.MaxValue);
        var half = new AiDotNet.TimeSeries.BayesianStructuralTimeSeriesModel<Half>(
            new AiDotNet.Models.Options.BayesianStructuralTimeSeriesOptions<Half> { IncludeTrend = false, IncludeRegression = false });
        var reference = new AiDotNet.TimeSeries.BayesianStructuralTimeSeriesModel<double>(
            new AiDotNet.Models.Options.BayesianStructuralTimeSeriesOptions<double> { IncludeTrend = false, IncludeRegression = false });

        half.Train(new Matrix<Half>(Count, 1), new Vector<Half>(y));
        var x = new Matrix<double>(Count, 1);
        reference.Train(x, new Vector<double>(y.Select(value => (double)value).ToArray()));

        double[] expected = GetPrivate<double[]>(reference, "_variances");
        double[] actual = GetPrivate<double[]>(half, "_variances");
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.False(double.IsNaN(actual[i]) || double.IsInfinity(actual[i]), $"Variance {i} is {actual[i]}.");
            AssertClose(expected[i], actual[i], HalfTolerance);
        }

        Half observationVariance = GetPrivate<Half>(half, "_observationVariance");
        Assert.False(Half.IsNaN(observationVariance) || Half.IsInfinity(observationVariance), $"The observation variance is {observationVariance}.");
        Assert.True((double)observationVariance > 0.0);
    }

    [Fact]
    public void DynamicRegression_Fit_Half_IsTheDoubleFitWhereTheSumOfSquaresPassesHalfMaxValue()
    {
        double[] y = WideSeries(Count, seed: 24);
        Assert.True(y.Sum(value => value * value) > (double)Half.MaxValue);
        var x = new Matrix<double>(Count, 1);
        var xHalf = new Matrix<Half>(Count, 1);
        for (int t = 0; t < Count; t++) (x[t, 0], xHalf[t, 0]) = (t % 3, (Half)(t % 3));
        var half = new AiDotNet.TimeSeries.DynamicRegressionWithARIMAErrors<Half>();
        var reference = new AiDotNet.TimeSeries.DynamicRegressionWithARIMAErrors<double>();

        half.Train(xHalf, new Vector<Half>(ToHalf(y)));
        reference.Train(x, new Vector<double>(y));

        double expected = Assert.IsType<double>(reference.GetModelMetadata().AdditionalInfo["InnovationVariance"]);
        AssertClose(expected, Assert.IsType<double>(half.GetModelMetadata().AdditionalInfo["InnovationVariance"]), HalfTolerance);
    }

    // ---- Half variances and standardizations in src/Finance and src/TimeSeries ----
    //
    // 400 sin(.): a std near 280 fits Half, the variance (8e4) does not, and neither do the larger squared deviations,
    // so the statistics overflow however the engine accumulates them.
    private static double[] WideSeries(int n, int seed)
        => Enumerable.Range(0, n).Select(i => (double)(Half)(400.0 * Math.Sin(0.9 * i + seed) + 20.0)).ToArray();

    private static double PopulationVariance(double[] values) => SumSquaredDeviations(values) / values.Length;

    private static Tensor<Half> Series3D(double[] values) => new Tensor<Half>(ToHalf(values), new[] { 1, values.Length, 1 });

    // (x - mean) / sqrt(variance + epsilon), element by element; an infinite std made every value 0.
    private static void AssertStandardized(double[] series, IEnumerable<Half> standardized, double std)
    {
        double mean = Mean(series);
        var actual = standardized.ToArray();
        Assert.Equal(series.Length, actual.Length);
        for (int i = 0; i < series.Length; i++)
        {
            double expected = (series[i] - mean) / std;
            Assert.True(Math.Abs((double)actual[i] - expected) <= HalfTolerance * Math.Max(Math.Abs(expected), 1.0),
                $"element {i}: expected {expected:R}, got {(double)actual[i]:R}");
        }
    }

    private static void AssertRevIN(double[] series, Tensor<Half> standardized)
        => AssertStandardized(series, standardized.ToArray(), Math.Sqrt(PopulationVariance(series) + 1e-5));

    // A private or protected member with out parameters: returns the result and the arguments as written back.
    private static (object? Result, object?[] Arguments) InvokeWithOut(
        Type declaringType, object target, string name, Type[] parameterTypes, params object?[] arguments)
    {
        var method = declaringType.GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic, null, parameterTypes, null)
            ?? throw new InvalidOperationException($"{declaringType.Name}.{name} was not found.");
        return (method.Invoke(target, arguments), arguments);
    }

    [Fact]
    public void TimeSeriesTokenizer_ApplyInstanceNorm_Half_HasAFiniteStd()
    {
        var series = WideSeries(Count, seed: 30);
        double std = Math.Sqrt(PopulationVariance(series) + 1e-5);

        var (normalized, mean, actualStd) = new AiDotNet.Finance.Tokenization.TimeSeriesTokenizer<Half>()
            .ApplyInstanceNorm(new Tensor<Half>(ToHalf(series), new[] { Count }));

        AssertClose(Mean(series), (double)mean, HalfTolerance);
        AssertClose(std, (double)actualStd, HalfTolerance);
        AssertStandardized(series, normalized.ToArray(), std);
    }

    private static void AssertNormalizationStatistics<TModel>(string methodName, bool takesDoubles = false) where TModel : AiDotNet.TimeSeries.TimeSeriesModelBase<Half>
    {
        var series = WideSeries(Count, seed: 31);
        var model = UninitializedHalfTimeSeries<TModel>();

        InvokeDeclared(typeof(TModel), model, methodName, takesDoubles ? (object)series : new Vector<Half>(ToHalf(series)));

        AssertClose(Mean(series), GetPrivate<double>(model, "_normMean"), HalfTolerance);
        AssertClose(Math.Sqrt(PopulationVariance(series)), GetPrivate<double>(model, "_normStd"), HalfTolerance);
    }

    [Fact]
    public void NBEATS_NormalizationStatistics_Half_HaveAFiniteStd()
        => AssertNormalizationStatistics<AiDotNet.TimeSeries.NBEATSModel<Half>>("ComputeNormalizationStatistics", takesDoubles: true);

    [Fact]
    public void NHiTS_NormalizationStatistics_Half_HaveAFiniteStd()
        => AssertNormalizationStatistics<AiDotNet.TimeSeries.NHiTSModel<Half>>("ComputeNormalizationStatistics");

    [Fact]
    public void TemporalFusionTransformer_NormStats_Half_HaveAFiniteStd()
        => AssertNormalizationStatistics<AiDotNet.TimeSeries.TemporalFusionTransformer<Half>>("ComputeNormStats", takesDoubles: true);

    // Two assets with a spread near 140: the scatter sums exceed Half.MaxValue, but the covariances fit.
    private static (Tensor<Half> Returns, double[] First, double[] Second) TwoWideAssets()
    {
        var first = WideSeries(Count, seed: 32).Select(value => value * 0.5).ToArray();
        var second = WideSeries(Count, seed: 33).Select(value => value * 0.5).ToArray();
        var data = new Half[2 * Count];
        for (int s = 0; s < Count; s++)
        {
            data[2 * s] = (Half)first[s];
            data[(2 * s) + 1] = (Half)second[s];
        }

        return (new Tensor<Half>(data, new[] { Count, 2 }), first, second);
    }

    private static double SampleCovariance(double[] a, double[] b)
    {
        double meanA = Mean(a), meanB = Mean(b), sum = 0;
        for (int i = 0; i < a.Length; i++) sum += (a[i] - meanA) * (b[i] - meanB);
        return sum / (a.Length - 1);
    }

    private static void AssertVolatilityModel(
        Func<Tensor<Half>, Tensor<Half>> realized, Func<Tensor<Half>, Tensor<Half>> covariance, Func<Tensor<Half>, Tensor<Half>> correlation)
    {
        var (returns, first, second) = TwoWideAssets();
        Assert.True(SumSquaredDeviations(first) > (double)Half.MaxValue);
        Assert.True(SumSquaredDeviations(second) > (double)Half.MaxValue);
        Assert.True(SampleCovariance(first, first) < (double)Half.MaxValue);
        Assert.True(SampleCovariance(second, second) < (double)Half.MaxValue);
        Assert.True(Math.Abs(SampleCovariance(first, second)) < (double)Half.MaxValue);

        var volatility = realized(returns).ToArray();
        AssertClose(Math.Sqrt(first.Average(r => r * r)), (double)volatility[0], HalfTolerance);
        AssertClose(Math.Sqrt(second.Average(r => r * r)), (double)volatility[1], HalfTolerance);

        var cov = covariance(returns).ToArray();
        AssertClose(SampleCovariance(first, first), (double)cov[0], HalfTolerance);
        AssertClose(SampleCovariance(first, second), (double)cov[1], HalfTolerance);
        AssertClose(SampleCovariance(second, first), (double)cov[2], HalfTolerance);
        AssertClose(SampleCovariance(second, second), (double)cov[3], HalfTolerance);

        var corr = correlation(returns).ToArray();
        double expected = SampleCovariance(first, second)
            / Math.Sqrt(SampleCovariance(first, first) * SampleCovariance(second, second));
        AssertClose(1.0, (double)corr[0], HalfTolerance);
        Assert.True(Math.Abs(expected - (double)corr[1]) <= HalfTolerance, $"correlation: expected {expected:R}, got {(double)corr[1]:R}");
    }

    [Fact]
    public void NeuralGARCH_VolatilityAndCovariance_Half_AreFiniteWhereTheSumsPassHalfMaxValue()
    {
        var model = UninitializedHalfNetwork<AiDotNet.Finance.Volatility.NeuralGARCH<Half>>();
        AssertVolatilityModel(model.CalculateRealizedVolatility, model.ComputeCovarianceMatrix, model.ComputeCorrelationMatrix);
    }

    [Fact]
    public void RealizedVolatilityTransformer_VolatilityAndCovariance_Half_AreFiniteWhereTheSumsPassHalfMaxValue()
    {
        var model = UninitializedHalfNetwork<AiDotNet.Finance.Volatility.RealizedVolatilityTransformer<Half>>();
        AssertVolatilityModel(model.CalculateRealizedVolatility, model.ComputeCovarianceMatrix, model.ComputeCorrelationMatrix);
    }

    [Fact]
    public void TradingAgent_SharpeRatio_Half_IsFiniteWhereTheSumOfSquaredDeviationsPassesHalfMaxValue()
    {
        // A portfolio alternating between 1 and 120: returns of 119 and -0.99, squared deviations near 3600 each.
        var values = Enumerable.Range(0, Count + 1).Select(i => (Half)(i % 2 == 0 ? 1.0 : 120.0)).ToList();
        var returns = new double[Count];
        for (int i = 1; i <= Count; i++)
            returns[i - 1] = (double)(Half)(((double)values[i] - (double)values[i - 1]) / (double)values[i - 1]);
        Assert.True(SumSquaredDeviations(returns) > (double)Half.MaxValue);
        var options = new AiDotNet.Models.Options.TradingAgentOptions<Half>();
        double std = Math.Sqrt(SumSquaredDeviations(returns) / (Count - 1));
        double expected = (Mean(returns) - options.RiskFreeRate / 252.0) / std * Math.Sqrt(252);

        var agent = (AiDotNet.Finance.Trading.Agents.FinancialDQNAgent<Half>)RuntimeHelpers.GetUninitializedObject(
            typeof(AiDotNet.Finance.Trading.Agents.FinancialDQNAgent<Half>));
        GC.SuppressFinalize(agent);
        SetPrivate(agent, "NumOps", AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<Half>());
        SetPrivate(agent, "PortfolioHistory", values);
        SetPrivate(agent, "TradingOptions", options);

        var sharpe = Assert.IsType<Half>(InvokeDeclared(
            typeof(AiDotNet.Finance.Trading.Agents.TradingAgentBase<Half>), agent, "CalculateSharpeRatio"));

        AssertClose(expected, (double)sharpe, HalfTolerance);
    }

    [Fact]
    public void STL_SeasonalEvolution_Half_IsFiniteWhereTheSumOfSquaresPassesHalfMaxValue()
    {
        // Three cycles of 12: the middle one about 100 above the others, so each change sums 12 squares near 1e4.
        const int period = 12;
        var seasonal = Enumerable.Range(0, 3 * period)
            .Select(i => (Half)((i / period == 1 ? 100.0 : 0.0) + 5.0 * Math.Sin(i))).ToArray();
        var expected = new double[2];
        for (int cycle = 0; cycle < 2; cycle++)
        {
            double sum = 0;
            for (int i = 0; i < period; i++)
            {
                double step = (double)seasonal[((cycle + 1) * period) + i] - (double)seasonal[(cycle * period) + i];
                sum += step * step;
            }

            Assert.True(sum > (double)Half.MaxValue);
            expected[cycle] = Math.Sqrt(sum);
        }

        var model = UninitializedHalfTimeSeries<AiDotNet.TimeSeries.STLDecomposition<Half>>();
        SetPrivate(model, "_stlOptions", new AiDotNet.Models.Options.STLDecompositionOptions<Half> { SeasonalPeriod = period });
        SetPrivate(model, "_seasonal", new Vector<Half>(seasonal));

        var changes = Assert.IsType<Vector<Half>>(InvokeDeclared(
            typeof(AiDotNet.TimeSeries.STLDecomposition<Half>), model, "AnalyzeSeasonalEvolution"));

        Assert.Equal(2, changes.Length);
        AssertClose(expected[0], (double)changes[0], HalfTolerance);
        AssertClose(expected[1], (double)changes[1], HalfTolerance);
    }

    [Fact]
    public void Crossformer_RevIN_Half_StandardizesWithAFiniteStd()
    {
        var series = WideSeries(Count, seed: 34);
        var model = UninitializedHalfNetwork<Crossformer<Half>>();
        AssertRevIN(series, Assert.IsAssignableFrom<Tensor<Half>>(InvokePrivate(model, "ApplyRevIN", Series3D(series), true)));
    }

    [Fact]
    public void ETSformer_InstanceNormalization_Half_StandardizesWithAFiniteStd()
    {
        var series = WideSeries(Count, seed: 35);
        AssertRevIN(series, UninitializedHalfNetwork<ETSformer<Half>>().ApplyInstanceNormalization(Series3D(series)));
    }

    [Fact]
    public void TFT_RevIN_Half_StandardizesWithAFiniteStd()
    {
        var series = WideSeries(Count, seed: 36);
        var model = UninitializedHalfNetwork<AiDotNet.Finance.Forecasting.Transformers.TFT<Half>>();
        AssertRevIN(series, Assert.IsAssignableFrom<Tensor<Half>>(InvokePrivate(model, "ApplyRevIN", Series3D(series), true)));
    }

    [Fact]
    public void TimesNet_RevIN_Half_StandardizesWithAFiniteStd()
    {
        var series = WideSeries(Count, seed: 37);
        var model = UninitializedHalfNetwork<TimesNet<Half>>();
        AssertRevIN(series, Assert.IsAssignableFrom<Tensor<Half>>(InvokePrivate(model, "ApplyRevIN", Series3D(series), true)));
    }

    [Fact]
    public void TimeMoE_InstanceStats_Half_HaveAFiniteStd()
    {
        var series = WideSeries(Count, seed: 38);
        var model = UninitializedHalfNetwork<TimeMoE<Half>>();

        var (_, arguments) = InvokeWithOut(typeof(TimeMoE<Half>), model, "ComputeInstanceStats",
            new[] { typeof(Tensor<Half>), typeof(Half[]).MakeByRefType(), typeof(Half[]).MakeByRefType() },
            new Tensor<Half>(ToHalf(series), new[] { 1, Count }), null, null);

        var means = Assert.IsType<Half[]>(arguments[1]);
        var stds = Assert.IsType<Half[]>(arguments[2]);
        AssertClose(Mean(series), (double)Assert.Single(means), HalfTolerance);
        AssertClose(Math.Sqrt(PopulationVariance(series) * Count / (Count - 1.0)), (double)Assert.Single(stds), HalfTolerance);
    }

    // FEDformer takes its RevIN statistics per feature from a flat input.
    private static void AssertFeatureStatistics<TModel>(string featureCountField) where TModel : NeuralNetworkBase<Half>
    {
        var series = WideSeries(Count, seed: 39);
        var model = UninitializedHalfNetwork<TModel>();
        SetPrivate(model, featureCountField, 1);
        var input = new Tensor<Half>(ToHalf(series), new[] { 1, Count, 1 });

        var mean = Assert.IsAssignableFrom<Tensor<Half>>(InvokePrivate(model, "CalculateInstanceMean", input));
        var std = Assert.IsAssignableFrom<Tensor<Half>>(InvokeDeclared(typeof(TModel), model, "CalculateInstanceStd", input, mean));

        AssertClose(Mean(series), (double)Assert.Single(mean.ToArray()), HalfTolerance);
        AssertClose(Math.Sqrt(PopulationVariance(series) + 1e-5), (double)Assert.Single(std.ToArray()), HalfTolerance);
    }

    // ITransformer and PatchTST take their RevIN statistics per (instance, feature) through the shared base helper (#2915).
    private static void AssertInstanceFeatureStatistics<TModel>(string featureCountField) where TModel : NeuralNetworkBase<Half>
    {
        var series = WideSeries(Count, seed: 39);
        var model = UninitializedHalfNetwork<TModel>();
        SetPrivate(model, featureCountField, 1);

        // The model's own RevIN forward, so a model that stopped saving either statistic for its reverse step fails here.
        var normalized = Assert.IsAssignableFrom<Tensor<Half>>(InvokeDeclared(typeof(TModel), model, "ApplyRevIN",
            new Tensor<Half>(ToHalf(series), new[] { 1, Count, 1 }), true));

        double std = Math.Sqrt(PopulationVariance(series) + 1e-5);
        AssertClose(Mean(series), (double)Assert.Single(GetPrivate<Tensor<Half>>(model, "_instanceMean").ToArray()), HalfTolerance);
        AssertClose(std, (double)Assert.Single(GetPrivate<Tensor<Half>>(model, "_instanceStd").ToArray()), HalfTolerance);
        AssertStandardized(series, normalized.ToArray(), std);
    }

    [Fact]
    public void FEDformer_InstanceStatistics_Half_HaveAFiniteStd() => AssertFeatureStatistics<FEDformer<Half>>("_numFeatures");

    [Fact]
    public void ITransformer_InstanceStatistics_Half_HaveAFiniteStd() => AssertInstanceFeatureStatistics<ITransformer<Half>>("_numFeatures");

    [Fact]
    public void PatchTST_InstanceStatistics_Half_HaveAFiniteStd() => AssertInstanceFeatureStatistics<PatchTST<Half>>("_baseNumFeatures");

    [Fact]
    public void FinancialPreprocessor_NormalizeZScore_Half_HasAFiniteStd()
    {
        var series = WideSeries(Count, seed: 40);
        double std = Math.Sqrt(SumSquaredDeviations(series) / (Count - 1));

        var normalized = new AiDotNet.Finance.Data.FinancialPreprocessor<Half>().NormalizeZScore(
            new Tensor<Half>(ToHalf(series), new[] { Count, 1 }), out var stats);

        AssertClose(Mean(series), (double)stats.Mean[0], HalfTolerance);
        AssertClose(std, (double)stats.StdDev[0], HalfTolerance);
        AssertStandardized(series, normalized.ToArray(), std);
    }

    private static void AssertOnTapeNormalization(string methodName, Tensor<Half> input, double[] series)
    {
        var model = UninitializedHalfNetwork<TimesNet<Half>>();
        var (result, arguments) = InvokeWithOut(typeof(AiDotNet.Finance.Base.ForecastingModelBase<Half>), model, methodName,
            new[] { typeof(Tensor<Half>), typeof(double), typeof(Vector<Half>).MakeByRefType(), typeof(Vector<Half>).MakeByRefType() },
            input, 1e-5, null, null);

        double std = Math.Sqrt(PopulationVariance(series) + 1e-5);
        AssertClose(Mean(series), (double)Assert.IsType<Vector<Half>>(arguments[2])[0], HalfTolerance);
        AssertClose(std, (double)Assert.IsType<Vector<Half>>(arguments[3])[0], HalfTolerance);
        AssertStandardized(series, Assert.IsAssignableFrom<Tensor<Half>>(result).ToArray(), std);
    }

    [Fact]
    public void ForecastingModelBase_NormalizeInstanceOnTape_Half_HasAFiniteStd()
    {
        var series = WideSeries(Count, seed: 41);
        AssertOnTapeNormalization("NormalizeInstanceOnTape", new Tensor<Half>(ToHalf(series), new[] { 1, Count }), series);
    }

    [Fact]
    public void ForecastingModelBase_NormalizePerFeatureOnTape_Half_HasAFiniteStd()
    {
        var series = WideSeries(Count, seed: 42);
        AssertOnTapeNormalization("NormalizePerFeatureOnTape", new Tensor<Half>(ToHalf(series), new[] { Count, 1 }), series);
    }

    [Theory]
    [InlineData(2.0)]
    [InlineData(-0.1)]
    [InlineData(double.NaN)]
    public void GIFTEval_RejectsQuantileLevelsOutsideZeroToOne(double level)
    {
        var (predictions, actuals, _, _) = LargeErrors(GiftHorizon);
        var benchmark = new GIFTEvalBenchmark<Half>();
        var series = new Tensor<Half>(NaiveHistory().Concat(actuals.ToArray()).ToArray(), new[] { 2 * GiftHorizon });
        var model = new Mock<ITimeSeriesFoundationModel<Half>>();
        model.Setup(m => m.Forecast(It.IsAny<Tensor<Half>>(), It.IsAny<double[]>())).Returns(predictions);

        Assert.Throws<ArgumentOutOfRangeException>(() => benchmark.ComputeQuantileLoss(predictions, actuals, level));
        Assert.Throws<ArgumentOutOfRangeException>(() => benchmark.ComputeCRPS(
            new Dictionary<double, Tensor<Half>> { [0.5] = predictions, [level] = predictions }, actuals));
        Assert.Throws<ArgumentOutOfRangeException>(() => benchmark.RunBenchmark(
            model.Object, new[] { series }, new[] { GiftHorizon }, new[] { 1 }, new[] { 0.5, level }));
    }

    // One outlier of 100 in each series and sin(i) elsewhere: scaled by max |x| and sqrt(n), every Half cross-product
    // of the shared sin terms fell below Half's smallest subnormal and the correlation (0.166) came back as 0.
    [Fact]
    public void InformationCoefficient_Pearson_Half_KeepsSmallCrossProducts()
    {
        const int n = 4000;
        var x = new double[n];
        var y = new double[n];
        x[0] = 100.0;
        y[1] = 100.0;
        for (int i = 2; i < n; i++)
        {
            x[i] = (double)(Half)Math.Sin(i);
            y[i] = x[i];
        }

        double mx = Mean(x), my = Mean(y), sxy = 0, sxx = 0, syy = 0;
        for (int i = 0; i < n; i++)
        {
            sxy += (x[i] - mx) * (y[i] - my);
            sxx += (x[i] - mx) * (x[i] - mx);
            syy += (y[i] - my) * (y[i] - my);
        }

        double expected = sxy / Math.Sqrt(sxx * syy);
        Assert.True(expected > 0.1);
        AssertClose(expected, (double)InformationCoefficient<Half>.Pearson(ToHalf(x), ToHalf(y)), HalfTolerance);
    }

    // 256^2 + 200^2 = 105536 passes Half.MaxValue; scaled by 256 and sqrt(2^20) each square rounded to a Half
    // subnormal step (2^-24), so the restored sum was off by percent. Widened to double it is exact.
    [Fact]
    public void SumOfSquaresAsDouble_Half_OverflowFallbackKeepsSmallSquaresExact()
    {
        var values = new Half[1 << 20];
        values[0] = (Half)256.0;
        values[1] = (Half)200.0;

        Assert.Equal(105536.0, TensorReductionHelper.SumOfSquaresAsDouble(new CpuEngine(), new Tensor<Half>(values, new[] { values.Length })));
    }

    // |r| of 2048 and 2050: the mean (2049) rounds to 2048 in Half, and centring at it gave a std of sqrt(2), not 1.
    [Fact]
    public void ARIMA_AnomalyThreshold_Half_CentresTheResidualsInDouble()
    {
        var model = UninitializedHalfTimeSeries<AiDotNet.TimeSeries.ARIMAModel<Half>>();
        SetPrivate(model, "_arimaOptions", new AiDotNet.Models.Options.ARIMAOptions<Half>());

        InvokeDeclared(typeof(AiDotNet.TimeSeries.ARIMAModel<Half>), model, "ComputeAnomalyThreshold",
            new Vector<Half>(new[] { (Half)2048.0, (Half)(-2050.0) }));

        Assert.Equal(1.0, (double)GetPrivate<Half>(model, "_residualStdDev"));
        Assert.Equal(2048.0, (double)GetPrivate<Half>(model, "_residualMean"));
    }
#endif
}

#if NET5_0_OR_GREATER
/// <summary>
/// Forecasters scale their series in double and round it to T afterwards. Half ends at 65,504 and has a step of 32 above
/// 32,768, so a series that Half can hold still loses its changes, or overflows, when it is rounded after its trend was
/// taken out but before its level was. Both models of a comparison get the same values: those Half can represent.
/// </summary>
public sealed class ForecasterHalfPrecisionTests
{
    private const int Lookback = 8;
    private const int Horizon = 2;
    private const int Length = 100;

    public static TheoryData<string> Models => new()
    {
        "DeepANT", "Autoformer", "Informer", "TemporalFusionTransformer", "NBEATS", "DLinear", "NLinear", "TiDE", "TCN",
    };

    public static TheoryData<string> ModelsAndDeepAR
    {
        get
        {
            var models = Models;
            models.Add("DeepAR");
            return models;
        }
    }

    private static TimeSeriesModelBase<T> Create<T>(string model, int learningEpochs = 1)
    {
        TimeSeriesRegressionOptions<T> options = model switch
        {
            "DeepANT" => new DeepANTOptions<T> { WindowSize = 2 * Lookback, Filters = 4, HiddenUnits = 4, DropoutRate = 0, Epochs = learningEpochs },
            "Autoformer" => new AutoformerOptions<T>
            {
                LookbackWindow = Lookback, ForecastHorizon = Horizon, LabelLength = 4, EmbeddingDim = 8, FeedForwardDim = 8, NumEncoderLayers = 1,
                NumAttentionHeads = 2, MovingAverageKernel = 3, DropoutRate = 0, Epochs = 1,
            },
            "Informer" => new InformerOptions<T>
            {
                LookbackWindow = Lookback, ForecastHorizon = Horizon, LabelLength = 4, EmbeddingDim = 8, FeedForwardDim = 8, NumEncoderLayers = 1,
                NumAttentionHeads = 2, Attention = InformerAttention.Full, DropoutRate = 0, Epochs = 1,
            },
            "TemporalFusionTransformer" => new TemporalFusionTransformerOptions<T>
            {
                LookbackWindow = Lookback, ForecastHorizon = Horizon, HiddenSize = 8, NumAttentionHeads = 2, NumLayers = 1, DropoutRate = 0, Epochs = 1,
            },
            "DeepAR" => new DeepAROptions<T>
            {
                LookbackWindow = Lookback, ForecastHorizon = Horizon, HiddenSize = 8, NumLayers = 1, DropoutRate = 0, NumSamples = 20, Epochs = learningEpochs, LearningRate = 0.01,
            },
            "NBEATS" => new NBEATSModelOptions<T>
            {
                LookbackWindow = Lookback, ForecastHorizon = Horizon, NumStacks = 2, HiddenLayerSize = 8, Epochs = 1, BatchSize = 32,
            },
            "DLinear" => new DLinearOptions<T> { LookbackWindow = Lookback, MovingAverageKernel = 3, Epochs = 1 },
            "NLinear" => new NLinearOptions<T> { LookbackWindow = Lookback, Epochs = 1 },
            "TiDE" => new TiDEOptions<T>
            {
                LookbackWindow = Lookback, ForecastHorizon = Horizon, HiddenSize = 8, DecoderOutputDim = 4, TemporalDecoderHiddenSize = 4,
                DropoutRate = 0, Epochs = 1,
            },
            "NHiTS" => new NHiTSOptions<T> { LookbackWindow = Lookback, ForecastHorizon = Horizon, HiddenLayerSize = 8, Epochs = 1 },
            "TCN" => new TimeSeriesRegressionOptions<T>(),
            _ => throw new ArgumentOutOfRangeException(nameof(model), model, "Unknown model."),
        };
        options.Seed = 3;
        options.Trend = AutoRegressiveTrend.ConstantAndLinear;
        return options switch
        {
            DeepANTOptions<T> o => new DeepANT<T>(o),
            AutoformerOptions<T> o => new AutoformerModel<T>(o),
            InformerOptions<T> o => new InformerModel<T>(o),
            TemporalFusionTransformerOptions<T> o => new TemporalFusionTransformer<T>(o),
            DeepAROptions<T> o => new DeepARModel<T>(o),
            NBEATSModelOptions<T> o => new NBEATSModel<T>(o),
            NHiTSOptions<T> o => new NHiTSModel<T>(o),
            DLinearOptions<T> o => new DLinearModel<T>(o),
            NLinearOptions<T> o => new NLinearModel<T>(o),
            TiDEOptions<T> o => new TiDEModel<T>(o),
            _ => View<T>(),
        };
    }

    private static TimeSeriesModelBase<T> View<T>()
    {
        var network = new TCN<T>(
            new NeuralNetworkArchitecture<T>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: Horizon),
            new TCNOptions<T> { LookbackWindow = Lookback, ForecastHorizon = Horizon, NumChannels = 4, KernelSize = 2, NumLayers = 2, DropoutRate = 0, Seed = 3 },
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(null, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = 0.001, MaxIterations = 1, BatchSize = 16, UseAdaptiveLearningRate = false,
            }));
        return Assert.IsAssignableFrom<TimeSeriesModelBase<T>>(network.AsTimeSeriesModel());
    }

    private static Matrix<T> Times<T>(int count, Func<int, T> convert)
    {
        var times = new Matrix<T>(count, 1);
        for (int i = 0; i < count; i++) times[i, 0] = convert(i);
        return times;
    }

    /// <summary>Gives both models the same parameters, rounded to Half, so that only the arithmetic differs.</summary>
    private static void ShareWeights(TimeSeriesModelBase<Half> half, TimeSeriesModelBase<double> exact)
    {
        Half[] weights = Array.ConvertAll(exact.GetParameters().ToArray(), value => (Half)value);
        half.SetParameters(new Vector<Half>(weights));
        exact.SetParameters(new Vector<double>(Array.ConvertAll(weights, value => (double)value)));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void ARisingSeries_KeepsItsSmallChangesInHalf(string name)
    {
        // Half has a step of 2 to 8 where the series starts, and of 32 at the level it ends on, which is the level the
        // detrended series has everywhere.
        Half[] series = Enumerable.Range(0, Length).Select(t => (Half)(1000 + 600.0 * t + 12 * Math.Sin(t))).ToArray();
        var exact = Create<double>(name);
        exact.Train(Times<double>(Length, i => i), new Vector<double>(Array.ConvertAll(series, value => (double)value)));
        var half = Create<Half>(name);
        half.Train(Times(Length, i => (Half)i), new Vector<Half>(series));
        ShareWeights(half, exact);

        double[] expected = exact.Predict(Times<double>(Length, i => i)).ToArray();
        Half[] actual = half.Predict(Times(Length, i => (Half)i)).ToArray();

        int[] early = Enumerable.Range(1, Length - 1).Where(t => expected[t] < 16000).ToArray();
        Assert.True(early.Length > 15, "The fixture has too few early values.");
        double worst = early.Max(t => Math.Abs(expected[t] - (double)actual[t]));
        Assert.True(worst <= 6, $"Half is {worst} away from double where its step is at most 8.");
    }

    [Theory]
    [MemberData(nameof(ModelsAndDeepAR))]
    public void ASeriesThatLeavesHalfWithoutItsTrend_StillTrains(string name)
    {
        // About 71,700 is left of the first value once the slope of about 693 is taken out.
        Half[] series = Enumerable.Range(0, 90).Select(t => (Half)(t == 0 ? 10000 : 500 + 700 * t)).ToArray();
        // DeepAR's network has to learn the level itself, as a multiple of the window's scale, and DeepANT's its place
        // between the smallest and the largest value. After one epoch both miss the range in double as well.
        const int epochs = 150;
        var half = Create<Half>(name, epochs);
        half.Train(Times(90, i => (Half)i), new Vector<Half>(series));
        Assert.All(half.GetParameters().ToArray(), value => Assert.True(Half.IsFinite(value)));
        // The series ends at 62,800.
        Assert.All(half.Forecast(new Vector<Half>(series), 2).ToArray(), value => Assert.InRange((double)value, 55000, 65504));

        var exact = Create<double>(name, epochs);
        exact.Train(Times<double>(90, i => i), new Vector<double>(Array.ConvertAll(series, value => (double)value)));
        Assert.All(exact.Forecast(new Vector<double>(Array.ConvertAll(series, value => (double)value)), 2).ToArray(),
            value => Assert.InRange(value, 55000, 65504));
        ShareWeights(half, exact);

        double[] expected = exact.Forecast(new Vector<double>(Array.ConvertAll(series, value => (double)value)), 2).ToArray();
        Half[] actual = half.Forecast(new Vector<Half>(series), 2).ToArray();
        // Autoformer normalizes what is left of its embedding (0.86) once the moving average is taken out (0.04), and so
        // enlarges its rounding. Measured in double alone: changing every embedding value by one rounding of Half (2^-11
        // of it, either sign) moves the forecast by 15.8 in the median and 57.9 at most of 1,000 draws. With 16 for
        // rounding the result, that is 74. TheStatistics_AreThoseOfDouble checks what this limit is too wide for.
        AssertClose(name, expected, actual, name == "Autoformer" ? 74 : 20);
    }

    /// <summary>
    /// Trained apart from the same seed, for the one epoch in which rounding has not yet steered the two trainings to
    /// different weights: after many epochs even float ends hundreds away from double on this series.
    /// </summary>
    [Fact]
    public void DeepAR_LearnsInHalfWhatItLearnsInDouble()
    {
        Half[] series = Enumerable.Range(0, 90).Select(t => (Half)(t == 0 ? 10000 : 500 + 700 * t)).ToArray();
        var exactSeries = new Vector<double>(Array.ConvertAll(series, value => (double)value));
        var half = Create<Half>("DeepAR");
        half.Train(Times(90, i => (Half)i), new Vector<Half>(series));
        var exact = Create<double>("DeepAR");
        exact.Train(Times<double>(90, i => i), exactSeries);

        AssertClose("DeepAR", exact.Forecast(exactSeries, 2).ToArray(), half.Forecast(new Vector<Half>(series), 2).ToArray());
    }

    [Theory]
    [MemberData(nameof(ModelsAndDeepAR))]
    public void ALevelNearTheEndOfHalf_IsForecastAsInDouble(string name)
    {
        // Steps of 32, the smallest Half has at this level.
        Half[] series = Enumerable.Range(0, Length).Select(t => (Half)(60000 + 32 * (t % 7 - 3))).ToArray();
        var exact = Create<double>(name);
        exact.Train(Times<double>(Length, i => i), new Vector<double>(Array.ConvertAll(series, value => (double)value)));
        var half = Create<Half>(name);
        half.Train(Times(Length, i => (Half)i), new Vector<Half>(series));
        ShareWeights(half, exact);

        double[] expected = exact.Forecast(new Vector<double>(Array.ConvertAll(series, value => (double)value)), 2).ToArray();
        Half[] actual = half.Forecast(new Vector<Half>(series), 2).ToArray();

        AssertClose(name, expected, actual);
    }

    /// <summary>A forecast beyond what Half can hold is Half's largest value, not infinity.</summary>
    [Theory]
    [MemberData(nameof(Models))]
    public void AForecastBeyondHalf_IsItsLargestValue(string name)
    {
        // 60,400 at the end, 600 more each step: the forecast leaves Half (65,504) after about nine steps.
        const int steps = 20;
        Half[] series = Enumerable.Range(0, Length).Select(t => (Half)(1000 + 600 * t)).ToArray();
        var exact = Create<double>(name);
        var exactSeries = new Vector<double>(Array.ConvertAll(series, value => (double)value));
        exact.Train(Times<double>(Length, i => i), exactSeries);
        var half = Create<Half>(name);
        half.Train(Times(Length, i => (Half)i), new Vector<Half>(series));
        ShareWeights(half, exact);

        double[] expected = exact.Forecast(exactSeries, steps).ToArray();
        Assert.True(expected[steps - 1] > 66000, $"The fixture's last forecast is {expected[steps - 1]}, inside Half.");
        AssertHeld(expected, half.Forecast(new Vector<Half>(series), steps).ToArray());
        AssertHeld(
            exact.Predict(Times<double>(Length + steps, i => i)).ToArray().Skip(Length).ToArray(),
            half.Predict(Times(Length + steps, i => (Half)i)).ToArray().Skip(Length).ToArray());

        void AssertHeld(double[] wanted, Half[] actual)
        {
            Assert.Equal(steps, wanted.Length);
            Assert.Equal(steps, actual.Length);
            for (int h = 0; h < steps; h++)
            {
                Assert.True(Half.IsFinite(actual[h]), $"Step {h} is {actual[h]}.");
                if (wanted[h] > 66000) Assert.Equal(Half.MaxValue, actual[h]);
            }
        }
    }

    /// <summary>
    /// What a Half model takes out of the series and puts back (level, scale and trend) is what the double model uses,
    /// to double's own rounding. Chronos has nothing to compare: it stores no statistics.
    /// </summary>
    [Theory]
    [InlineData("DeepANT", "_scaleMin", "_scaleRange")]
    [InlineData("Autoformer", "_scaleMean", "_scaleStd")]
    [InlineData("Informer", "_scaleMean", "_scaleStd")]
    [InlineData("TemporalFusionTransformer", "_normMean", "_normStd")]
    [InlineData("NBEATS", "_normMean", "_normStd")]
    [InlineData("NHiTS", "_normMean", "_normStd")]
    [InlineData("DLinear", "_xMean", "_xStd", "_yMean", "_yStd")]
    [InlineData("NLinear", "_xMean", "_xStd", "_yMean", "_yStd")]
    [InlineData("TiDE", "_windowMeans", "_windowStds", "_targetMean", "_targetStd")]
    [InlineData("TCN", "_mean", "_deviation")]
    [InlineData("DeepAR", "_ageMean", "_ageStd")]
    public void TheStatistics_AreThoseOfDouble(string name, params string[] fields)
    {
        const BindingFlags hidden = BindingFlags.Instance | BindingFlags.NonPublic;
        Half[] series = Enumerable.Range(0, Length).Select(t => (Half)(1000 + 600.0 * t + 12 * Math.Sin(t))).ToArray();
        var exact = Create<double>(name);
        exact.Train(Times<double>(Length, i => i), new Vector<double>(Array.ConvertAll(series, value => (double)value)));
        var half = Create<Half>(name);
        half.Train(Times(Length, i => (Half)i), new Vector<Half>(series));

        foreach (string field in fields)
        {
            object expected = exact.GetType().GetField(field, hidden)!.GetValue(exact)!;
            object actual = half.GetType().GetField(field, hidden)!.GetValue(half)!;
            AssertSame(expected as double[] ?? new[] { (double)expected }, actual as double[] ?? new[] { (double)actual });
        }

        double[] Trend<T>(TimeSeriesModelBase<T> model)
        {
            var offset = typeof(TimeSeriesModelBase<T>).GetMethod("TrendOffsetAt", hidden)!;
            return Enumerable.Range(0, Length + Horizon).Select(t => (double)offset.Invoke(model, new object[] { t })!).ToArray();
        }

        double[] trend = Trend(exact);
        AssertSame(trend, Trend(half));
        if (name != "DeepAR") return;

        // DeepAR scales each window by its own level.
        var window = new Tensor<double>(Enumerable.Range(0, Lookback).Select(t => (double)series[t] - trend[t]).ToArray(), new[] { 1, Lookback });
        double[] Scales(object model)
        {
            object network = model.GetType().GetField("_network", hidden)!.GetValue(model)!;
            return ((Tensor<double>)network.GetType().GetMethod("WindowScales", hidden)!.Invoke(network, new object[] { window })!).ToArray();
        }

        AssertSame(Scales(exact), Scales(half));
    }

    private static void AssertSame(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i], expected[i] - 1e-12 * Math.Abs(expected[i]), expected[i] + 1e-12 * Math.Abs(expected[i]));
    }

    [Fact]
    public void CovariatesOfTheView_AreScaledInDouble()
    {
        const BindingFlags hidden = BindingFlags.Instance | BindingFlags.NonPublic;
        var view = View<Half>();
        // Half would round this mean to 60,032.
        view.GetType().GetField("_covariateMeans", hidden)!.SetValue(view, new[] { 60017.0 });
        view.GetType().GetField("_covariateDeviations", hidden)!.SetValue(view, new[] { 10.0 });
        var covariates = new Matrix<Half>(2, 1);
        covariates[0, 0] = (Half)60000;
        covariates[1, 0] = (Half)60032;
        var scaled = (Matrix<Half>)view.GetType().GetMethod("Standardized", hidden)!.Invoke(view, new object[] { covariates })!;
        Assert.Equal((Half)(-1.7), scaled[0, 0]);
        Assert.Equal((Half)1.5, scaled[1, 0]);
    }

    /// <summary>Files written while TiDE kept its statistics as tensors open with the same answers.</summary>
    [Fact]
    public void TiDE_ReadsStatisticsSavedAsTensors()
    {
        var series = new Vector<double>(Enumerable.Range(0, Length).Select(t => 50 + 5 * Math.Sin(t)).ToArray());
        var model = Create<double>("TiDE");
        model.Train(Times<double>(Length, i => i), series);
        const BindingFlags hidden = BindingFlags.Instance | BindingFlags.NonPublic;
        object state = typeof(TimeSeriesModelBase<double>).GetProperty("DeclaredState", hidden)!.GetValue(model)!;
        var entries = ((System.Collections.IEnumerable)state.GetType().GetField("_entries", hidden)!.GetValue(state)!).Cast<object>()
            .Where(entry => ((string)entry.GetType().GetField("Name")!.GetValue(entry)!)
                is "TiDEModel._inputMeans" or "TiDEModel._inputStds" or "TiDEModel._windowMeans" or "TiDEModel._windowStds").ToArray();
        Assert.Equal(4, entries.Length);
        var readOnly = entries[0].GetType().GetField("ReadOnly")!;
        foreach (object entry in entries) readOnly.SetValue(entry, !(bool)readOnly.GetValue(entry)!);
        byte[] earlier = model.Serialize();

        var restored = Create<double>("TiDE");
        restored.Deserialize(earlier);
        double[] forecast = model.Forecast(series, 3).ToArray();
        Assert.Equal(3, forecast.Length);
        Assert.Equal(forecast, restored.Forecast(series, 3).ToArray());
    }

    private static void AssertClose(string name, double[] expected, Half[] actual, double limit = 20)
    {
        // Half of Half's step of 32, and what the network's own arithmetic adds. DeepAR divides by the level instead of taking
        // it out, so one rounding in its network (2^-11 of the value) is up to 32 here, and 200 is about six of them.
        double tolerance = name == "DeepAR" ? 200 : limit;
        Assert.Equal(Horizon, expected.Length);
        Assert.Equal(Horizon, actual.Length);
        for (int h = 0; h < Horizon; h++) Assert.InRange((double)actual[h], expected[h] - tolerance, expected[h] + tolerance);
    }
}
#endif
