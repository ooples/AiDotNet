using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text;
using AiDotNet.Classification;
using AiDotNet.Classification.Calibration;
using AiDotNet.Classification.Linear;
using AiDotNet.Classification.Meta;
using AiDotNet.Classification.MultiLabel;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.Trees;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Regression.MixedEffects;
using AiDotNet.Regression.MultiOutput;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.Serialization;

[Collection("LicensingTests")]
public class ClassificationRegressionSerializationParityAuditTests
{
    private readonly ITestOutputHelper _output;

    public ClassificationRegressionSerializationParityAuditTests(ITestOutputHelper output)
    {
        _output = output;
        new TrialStateManager().Reset();
    }

    [Fact(Timeout = 300000)]
    public async Task AuditAllClassifiers_SerializeDeserializeCloneDeepCopy_Parity()
    {
        await System.Threading.Tasks.Task.Yield();
        var assembly = typeof(ClassifierBase<double>).Assembly;
        var classifierTypes = assembly.GetTypes()
            .Where(t => !t.IsAbstract && !t.IsInterface && t.IsPublic)
            .Where(t => t.Namespace != null && t.Namespace.StartsWith("AiDotNet.Classification", StringComparison.Ordinal))
            .Where(t => t.IsGenericTypeDefinition && t.GetGenericArguments().Length == 1)
            .Select(t =>
            {
                try { return t.MakeGenericType(typeof(double)); }
                catch { return null; }
            })
            .Where(t => t != null && typeof(IFullModel<double, Matrix<double>, Vector<double>>).IsAssignableFrom(t))
            .Where(t => !typeof(MultiLabelClassifierBase<double>).IsAssignableFrom(t!))
            .OrderBy(t => t!.FullName)
            .ToList();

        var failures = new List<string>();
        int passed = 0;

        foreach (var type in classifierTypes!)
        {
            new TrialStateManager().Reset();
            IFullModel<double, Matrix<double>, Vector<double>>? model = null;
            IFullModel<double, Matrix<double>, Vector<double>>? fresh = null;
            try
            {
                model = CreateClassifierInstance(type!);
                fresh = CreateClassifierInstance(type!);
            }
            catch (Exception ex)
            {
                failures.Add($"FAIL (ctor) {type!.Name}: {ex}");
                continue;
            }

            if (model == null || fresh == null)
            {
                failures.Add($"FAIL (ctor) {type!.Name}: no model factory available.");
                continue;
            }

            try
            {
                var (trainX, trainY, testX) = CreateClassificationData(type!.Name);
                model.Train(trainX, trainY);
                var origPred = model.Predict(testX);
                Assert.Equal(testX.Rows, origPred.Length);

                // 1. Serialize -> Deserialize
                var bytes = model.Serialize();
                fresh.Deserialize(bytes);
                var deserPred = fresh.Predict(testX);
                AssertVectorsEqual(origPred, deserPred, $"{type.Name} [Serialize/Deserialize]");

                // 2. Clone
                var cloned = model.Clone();
                var clonePred = cloned.Predict(testX);
                AssertVectorsEqual(origPred, clonePred, $"{type.Name} [Clone]");

                // 3. DeepCopy
                var copied = model.DeepCopy();
                var copyPred = copied.Predict(testX);
                AssertVectorsEqual(origPred, copyPred, $"{type.Name} [DeepCopy]");

                // 4. Probabilistic parity if supported
                if (model is IProbabilisticClassifier<double> origProb)
                {
                    var deserProb = Assert.IsAssignableFrom<IProbabilisticClassifier<double>>(fresh);
                    var cloneProb = Assert.IsAssignableFrom<IProbabilisticClassifier<double>>(cloned);
                    var copyProb = Assert.IsAssignableFrom<IProbabilisticClassifier<double>>(copied);
                    var origProbs = origProb.PredictProbabilities(testX);
                    Assert.Equal(testX.Rows, origProbs.Rows);
                    Assert.Equal(2, origProbs.Columns);
                    AssertMatricesEqual(origProbs, deserProb.PredictProbabilities(testX), $"{type.Name} [Serialize/Deserialize Probs]");
                    AssertMatricesEqual(origProbs, cloneProb.PredictProbabilities(testX), $"{type.Name} [Clone Probs]");
                    AssertMatricesEqual(origProbs, copyProb.PredictProbabilities(testX), $"{type.Name} [DeepCopy Probs]");
                }

                passed++;
                _output.WriteLine($"PASS {type.Name}");
            }
            catch (Exception ex)
            {
                var msg = $"FAIL {type!.Name}: {ex.GetType().Name}: {ex.Message}";
                _output.WriteLine(msg);
                failures.Add(msg);
            }
        }

        _output.WriteLine($"SUMMARY Classifiers: Passed={passed}, Failed={failures.Count}");
        if (failures.Count > 0)
        {
            Assert.Fail($"Classifier parity failures ({failures.Count}):\n" + string.Join("\n", failures));
        }
    }

    [Fact(Timeout = 300000)]
    public async Task AuditAllRegressors_SerializeDeserializeCloneDeepCopy_Parity()
    {
        await System.Threading.Tasks.Task.Yield();
        var assembly = typeof(RegressionBase<double>).Assembly;
        var regressorTypes = assembly.GetTypes()
            .Where(t => !t.IsAbstract && !t.IsInterface && t.IsPublic)
            .Where(t => t.Namespace != null && t.Namespace.StartsWith("AiDotNet.Regression", StringComparison.Ordinal))
            .Where(t => t.IsGenericTypeDefinition && t.GetGenericArguments().Length == 1)
            .Select(t =>
            {
                try { return t.MakeGenericType(typeof(double)); }
                catch { return null; }
            })
            .Where(t => t != null && typeof(IFullModel<double, Matrix<double>, Vector<double>>).IsAssignableFrom(t))
            .OrderBy(t => t!.FullName)
            .ToList();

        var failures = new List<string>();
        int passed = 0;

        foreach (var type in regressorTypes!)
        {
            new TrialStateManager().Reset();
            IFullModel<double, Matrix<double>, Vector<double>>? model = null;
            IFullModel<double, Matrix<double>, Vector<double>>? fresh = null;
            try
            {
                model = CreateRegressorInstance(type!);
                fresh = CreateRegressorInstance(type!);
            }
            catch (Exception ex)
            {
                failures.Add($"FAIL (ctor) {type!.Name}: {ex}");
                continue;
            }

            if (model == null || fresh == null)
            {
                failures.Add($"FAIL (ctor) {type!.Name}: no model factory available.");
                continue;
            }

            try
            {
                var (trainX, trainY, testX) = CreateRegressionData(type!.Name);
                model.Train(trainX, trainY);
                var origPred = model.Predict(testX);
                Assert.Equal(testX.Rows, origPred.Length);

                // 1. Serialize -> Deserialize
                var bytes = model.Serialize();
                fresh.Deserialize(bytes);
                var deserPred = fresh.Predict(testX);
                AssertVectorsEqual(origPred, deserPred, $"{type.Name} [Serialize/Deserialize]");

                // 2. Clone
                var cloned = model.Clone();
                var clonePred = cloned.Predict(testX);
                AssertVectorsEqual(origPred, clonePred, $"{type.Name} [Clone]");

                // 3. DeepCopy
                var copied = model.DeepCopy();
                var copyPred = copied.Predict(testX);
                AssertVectorsEqual(origPred, copyPred, $"{type.Name} [DeepCopy]");

                // 4. Probabilistic parity if supported
                if (model is IProbabilisticClassifier<double> origProb)
                {
                    var deserProb = Assert.IsAssignableFrom<IProbabilisticClassifier<double>>(fresh);
                    var cloneProb = Assert.IsAssignableFrom<IProbabilisticClassifier<double>>(cloned);
                    var copyProb = Assert.IsAssignableFrom<IProbabilisticClassifier<double>>(copied);
                    var origProbs = origProb.PredictProbabilities(testX);
                    Assert.Equal(testX.Rows, origProbs.Rows);
                    Assert.Equal(2, origProbs.Columns);
                    AssertMatricesEqual(origProbs, deserProb.PredictProbabilities(testX), $"{type.Name} [Serialize/Deserialize Probs]");
                    AssertMatricesEqual(origProbs, cloneProb.PredictProbabilities(testX), $"{type.Name} [Clone Probs]");
                    AssertMatricesEqual(origProbs, copyProb.PredictProbabilities(testX), $"{type.Name} [DeepCopy Probs]");
                }

                passed++;
                _output.WriteLine($"PASS {type.Name}");
            }
            catch (Exception ex)
            {
                var msg = $"FAIL {type!.Name}: {ex.GetType().Name}: {ex.Message}";
                _output.WriteLine(msg);
                failures.Add(msg);
            }
        }

        _output.WriteLine($"SUMMARY Regressors: Passed={passed}, Failed={failures.Count}");
        if (failures.Count > 0)
        {
            Assert.Fail($"Regressor parity failures ({failures.Count}):\n" + string.Join("\n", failures));
        }
    }

    private static IFullModel<double, Matrix<double>, Vector<double>>? CreateClassifierInstance(Type type)
    {
        if (type == typeof(BaggingClassifier<double>))
            return new BaggingClassifier<double>(() => new DecisionTreeClassifier<double>());
        if (type == typeof(OneVsRestClassifier<double>))
            return new OneVsRestClassifier<double>(() => new RidgeClassifier<double>());
        if (type == typeof(OneVsOneClassifier<double>))
            return new OneVsOneClassifier<double>(() => new RidgeClassifier<double>());
        if (type == typeof(CalibratedClassifier<double>))
            return new CalibratedClassifier<double>(new RidgeClassifier<double>());
        if (type == typeof(AiDotNet.Classification.SVM.SupportVectorClassifier<double>))
            return new AiDotNet.Classification.SVM.SupportVectorClassifier<double>(new SVMOptions<double> { Probability = true });
        if (type == typeof(AiDotNet.Classification.SVM.NuSupportVectorClassifier<double>))
            return new AiDotNet.Classification.SVM.NuSupportVectorClassifier<double>(new SVMOptions<double> { Probability = true });

        var ctor = type.GetConstructors().FirstOrDefault(c => c.GetParameters().All(p => p.IsOptional));
        if (ctor != null)
        {
            var args = ctor.GetParameters().Select(p => p.DefaultValue).ToArray();
            return (IFullModel<double, Matrix<double>, Vector<double>>)ctor.Invoke(args);
        }
        return null;
    }

    private static IFullModel<double, Matrix<double>, Vector<double>>? CreateRegressorInstance(Type type)
    {
        if (type == typeof(LinearMixedModel<double>))
            return new LinearMixedModel<double>().AddRandomIntercept("Group", 0);
        if (type == typeof(GeneralizedLinearMixedModel<double>))
            return new GeneralizedLinearMixedModel<double>().AddRandomIntercept("Group", 0);

        var ctor = type.GetConstructors().FirstOrDefault(c => c.GetParameters().All(p => p.IsOptional));
        if (ctor != null)
        {
            var args = ctor.GetParameters().Select(p => p.DefaultValue).ToArray();
            return (IFullModel<double, Matrix<double>, Vector<double>>)ctor.Invoke(args);
        }
        return null;
    }

    [Fact(Timeout = 120000)]
    public async Task MultiOutputRegressor_SerializeDeserializeCloneDeepCopy_Parity()
    {
        await System.Threading.Tasks.Task.Yield();
        var (trainX, _, testX) = CreateRegressionData("MultiOutputRegressor");
        var trainY = new Matrix<double>(trainX.Rows, 2);
        for (int i = 0; i < trainX.Rows; i++)
        {
            trainY[i, 0] = 2.0 * trainX[i, 0] - trainX[i, 1] + 0.5;
            trainY[i, 1] = -trainX[i, 0] + 3.0 * trainX[i, 2] - 1.0;
        }

        var model = new MultiOutputRegressor<double>(() => new RidgeRegression<double>());
        model.Train(trainX, trainY);
        var origPred = model.Predict(testX);
        Assert.Equal(testX.Rows, origPred.Rows);
        Assert.Equal(2, origPred.Columns);

        var bytes = model.Serialize();
        var fresh = new MultiOutputRegressor<double>(() => new RidgeRegression<double>());
        fresh.Deserialize(bytes);
        AssertMatricesEqual(origPred, fresh.Predict(testX), "MultiOutputRegressor [Serialize/Deserialize]");

        var cloned = model.Clone();
        AssertMatricesEqual(origPred, cloned.Predict(testX), "MultiOutputRegressor [Clone]");

        var copied = model.DeepCopy();
        AssertMatricesEqual(origPred, copied.Predict(testX), "MultiOutputRegressor [DeepCopy]");
    }

    private static (Matrix<double>, Vector<double>, Matrix<double>) CreateClassificationData(string typeName)
    {
        var rng = new Random(42);
        int n = 40;
        int d = 3;
        var trainX = new Matrix<double>(n, d);
        var trainY = new Vector<double>(n);
        var testX = new Matrix<double>(10, d);

        bool binaryFeatures = typeName.Contains("Bernoulli");
        bool nonNegative = typeName.Contains("Multinomial") || typeName.Contains("Complement") || typeName.Contains("Categorical");

        for (int i = 0; i < n; i++)
        {
            int cls = i < n / 2 ? 0 : 1;
            trainY[i] = cls;
            for (int j = 0; j < d; j++)
            {
                if (binaryFeatures)
                    trainX[i, j] = rng.NextDouble() < (cls == 1 ? 0.8 : 0.2) ? 1.0 : 0.0;
                else if (nonNegative)
                    trainX[i, j] = Math.Floor(rng.NextDouble() * 3.0) + (cls == 1 ? 2.0 : 0.0);
                else
                    trainX[i, j] = (cls == 1 ? 2.0 : -2.0) + (rng.NextDouble() - 0.5);
            }
        }

        for (int i = 0; i < 10; i++)
        {
            for (int j = 0; j < d; j++)
            {
                if (binaryFeatures)
                    testX[i, j] = rng.NextDouble() < 0.5 ? 1.0 : 0.0;
                else if (nonNegative)
                    testX[i, j] = Math.Floor(rng.NextDouble() * 5.0);
                else
                    testX[i, j] = (rng.NextDouble() - 0.5) * 4.0;
            }
        }

        return (trainX, trainY, testX);
    }

    private static (Matrix<double>, Vector<double>, Matrix<double>) CreateRegressionData(string typeName)
    {
        var rng = new Random(42);
        int n = 40;
        int d = typeName.Contains("SimpleRegression") || typeName.Contains("IsotonicRegression") ? 1 : 3;
        var trainX = new Matrix<double>(n, d);
        var trainY = new Vector<double>(n);
        var testX = new Matrix<double>(10, d);

        bool positiveY = typeName.Contains("Gamma") || typeName.Contains("InverseGaussian") || typeName.Contains("Poisson")
            || typeName.Contains("NegativeBinomial") || typeName.Contains("Tweedie") || typeName.Contains("ZeroInflated");
        bool unitIntervalY = typeName.Contains("BetaRegression") || typeName.Contains("LogisticRegression") || typeName.Contains("GeneralizedLinearMixedModel");

        bool isMixed = typeName.Contains("MixedModel");

        for (int i = 0; i < n; i++)
        {
            double sum = 0;
            for (int j = 0; j < d; j++)
            {
                double val = (isMixed && j == 0) ? (i % 4) : (isMixed ? (rng.NextDouble() * 2.0 - 1.0) : (i / (double)n) * 2.0 + (rng.NextDouble() - 0.5) * 0.2);
                trainX[i, j] = val;
                sum += (j + 1) * val;
            }
            if (unitIntervalY)
                trainY[i] = (typeName.Contains("LogisticRegression") || typeName.Contains("GeneralizedLinearMixedModel")) ? (sum > 0.5 ? 1.0 : 0.0) : Math.Max(0.05, Math.Min(0.95, 1.0 / (1.0 + Math.Exp(-sum + 2.0))));
            else if (positiveY)
                trainY[i] = Math.Max(1.0, Math.Round(Math.Abs(sum) + 1.0));
            else
                trainY[i] = sum + 0.5;
        }

        for (int i = 0; i < 10; i++)
        {
            for (int j = 0; j < d; j++)
            {
                testX[i, j] = (isMixed && j == 0) ? (i % 4) : (i / 10.0) * 2.0 + 0.1;
            }
        }

        return (trainX, trainY, testX);
    }

    private static bool IsFinite(double v) => !double.IsNaN(v) && !double.IsInfinity(v);

    private static void AssertVectorsEqual(Vector<double> expected, Vector<double> actual, string context)
    {
        Assert.True(expected.Length > 0, $"{context}: empty baseline predictions");
        if (expected.Length != actual.Length)
            throw new Exception($"{context}: length mismatch {expected.Length} != {actual.Length}");

        for (int i = 0; i < expected.Length; i++)
        {
            double e = expected[i];
            double a = actual[i];
            Assert.True(IsFinite(e), $"{context}: non-finite expected value at index {i}: {e}");
            Assert.True(IsFinite(a), $"{context}: non-finite actual value at index {i}: {a}");
            if (e.Equals(a)) continue;
            if (Math.Abs(e - a) > 1e-6 * Math.Max(1.0, Math.Abs(e)))
            {
                throw new Exception($"{context}: index {i} mismatch: expected {e:G10}, actual {a:G10}");
            }
        }
    }

    private static void AssertMatricesEqual(Matrix<double> expected, Matrix<double> actual, string context)
    {
        Assert.True(expected.Rows > 0 && expected.Columns > 0, $"{context}: empty baseline predictions");
        if (expected.Rows != actual.Rows || expected.Columns != actual.Columns)
            throw new Exception($"{context}: shape mismatch ({expected.Rows}x{expected.Columns}) != ({actual.Rows}x{actual.Columns})");

        for (int r = 0; r < expected.Rows; r++)
        {
            for (int c = 0; c < expected.Columns; c++)
            {
                double e = expected[r, c];
                double a = actual[r, c];
                Assert.True(IsFinite(e), $"{context}: non-finite expected value at [{r},{c}]: {e}");
                Assert.True(IsFinite(a), $"{context}: non-finite actual value at [{r},{c}]: {a}");
                if (e.Equals(a)) continue;
                if (Math.Abs(e - a) > 1e-6 * Math.Max(1.0, Math.Abs(e)))
                {
                    throw new Exception($"{context}: [{r},{c}] mismatch: expected {e:G10}, actual {a:G10}");
                }
            }
        }
    }
}
