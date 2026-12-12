using AiDotNet.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Base test class for classification models. Tests deep mathematical invariants
/// that any correctly implemented classifier must satisfy.
/// </summary>
/// <remarks>
/// Fixtures and assertion math remain in double precision so class-label checks and accuracy
/// thresholds keep their original meaning. Only the model boundary is converted to <typeparamref name="T"/>.
/// </remarks>
public abstract class ClassificationModelTestBase<T> : System.IDisposable
{
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    protected static Matrix<T> ToT(Matrix<double> matrix)
    {
        if (typeof(T) == typeof(double)) return (Matrix<T>)(object)matrix;

        var converted = new Matrix<T>(matrix.Rows, matrix.Columns);
        for (int row = 0; row < matrix.Rows; row++)
            for (int column = 0; column < matrix.Columns; column++)
                converted[row, column] = NumOps.FromDouble(matrix[row, column]);
        return converted;
    }

    protected static Vector<T> ToT(Vector<double> vector)
    {
        if (typeof(T) == typeof(double)) return (Vector<T>)(object)vector;

        var converted = new Vector<T>(vector.Length);
        for (int i = 0; i < vector.Length; i++)
            converted[i] = NumOps.FromDouble(vector[i]);
        return converted;
    }

    protected static Vector<double> ToD(Vector<T> vector)
    {
        if (typeof(T) == typeof(double)) return (Vector<double>)(object)vector;

        var converted = new Vector<double>(vector.Length);
        for (int i = 0; i < vector.Length; i++)
            converted[i] = NumOps.ToDouble(vector[i]);
        return converted;
    }

    /// <summary>
    /// Reclaim memory between tests (shared model-family teardown). xUnit constructs a fresh
    /// test-class instance per test and calls Dispose() afterward, so this clears the
    /// InferenceWeightCache and compacts the LOH between model classes — keeping committed memory
    /// from accumulating across a shard. Pure hygiene; no test-observable behavior change.
    /// </summary>
    public virtual void Dispose()
    {
        // Reclaim must be unconditional: a throwing derived DisposeCore() must not skip the
        // shared GC gate, or heavy shards reintroduce cross-test memory buildup / OOM.
        try
        {
            DisposeCore();
        }
        finally
        {
            ModelFamilyTestGcGate.ReclaimBetweenTests();
        }
    }

    /// <summary>
    /// Override in a derived test class to add its own teardown while preserving the
    /// shared <see cref="ModelFamilyTestGcGate.ReclaimBetweenTests"/> call.
    /// </summary>
    protected virtual void DisposeCore()
    {
    }

    protected abstract IFullModel<T, Matrix<T>, Vector<T>> CreateModel();

    protected virtual int TrainSamples => 120;
    protected virtual int TestSamples => 30;
    protected virtual int Features => 3;
    protected virtual int NumClasses => 2;

    /// <summary>
    /// Generates training/test data. Override for models requiring specific data distributions
    /// (e.g., non-negative counts for MultinomialNB).
    /// </summary>
    protected virtual (Matrix<double> X, Vector<double> Y) GenerateData(int samples, int features, int nClasses, Random rng)
        => ModelTestHelpers.GenerateClassificationData(samples, features, nClasses, rng);

    /// <summary>
    /// Whether this model exposes flat parameter vectors. Meta/ensemble/tree classifiers
    /// that delegate to sub-models return empty parameters and should set this to false.
    /// </summary>
    protected virtual bool HasFlatParameters => true;

    // =====================================================
    // MATHEMATICAL INVARIANT: Predictions Are Valid Class Labels
    // Every prediction must be in {0, 1, ..., K-1}. No floats, no negatives,
    // no out-of-range. This catches silent type coercion bugs.
    // =====================================================

    [ScaledFact(60000)]
    public async Task Predictions_ShouldBeValidClassLabels()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);
        var (testX, _) = GenerateData(TestSamples, Features, NumClasses, rng);

        model.Train(ToT(trainX), ToT(trainY));
        var predictions = ToD(model.Predict(ToT(testX)));

        for (int i = 0; i < predictions.Length; i++)
        {
            double p = predictions[i];
            Assert.False(double.IsNaN(p), $"Prediction[{i}] is NaN.");
            Assert.False(double.IsInfinity(p), $"Prediction[{i}] is Infinity.");

            double rounded = Math.Round(p);
            Assert.True(rounded >= 0 && rounded < NumClasses,
                $"Prediction[{i}] = {p:F4} (rounded={rounded}) is not a valid class in [0, {NumClasses}).");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Better Than Random on Separable Data
    // On data with well-separated Gaussian clusters (σ=0.5, center spacing=4),
    // ANY classifier should beat uniform random (1/K).
    // Failing this means the model isn't learning at all.
    // =====================================================

    [ScaledFact(60000)]
    public async Task Accuracy_ShouldBeatChance_OnSeparableData()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);
        var (testX, testY) = GenerateData(TestSamples, Features, NumClasses, rng);

        model.Train(ToT(trainX), ToT(trainY));
        var predictions = ToD(model.Predict(ToT(testX)));

        double accuracy = ModelTestHelpers.CalculateAccuracy(testY, predictions);
        double chanceLevel = 1.0 / NumClasses;
        Assert.True(accuracy > chanceLevel,
            $"Accuracy = {accuracy:F4}, chance = {chanceLevel:F4}. " +
            "Classifier is not learning from separable Gaussian data.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: High Accuracy on Perfectly Separable Data
    // With center spacing >> cluster std (4.0 vs 0.5), accuracy should be > 80%.
    // =====================================================

    [ScaledFact(60000)]
    public async Task Accuracy_ShouldBeHigh_OnPerfectlySeparableData()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);
        var (testX, testY) = GenerateData(TestSamples, Features, NumClasses, rng);

        model.Train(ToT(trainX), ToT(trainY));
        var predictions = ToD(model.Predict(ToT(testX)));

        double accuracy = ModelTestHelpers.CalculateAccuracy(testY, predictions);
        Assert.True(accuracy > 0.8,
            $"Accuracy = {accuracy:F4} on perfectly separable data (should be >80%). " +
            "Classifier may have a decision boundary bug.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Training Accuracy ≥ Test Accuracy
    // The model should fit training data at least as well as test data.
    // =====================================================

    [ScaledFact(60000)]
    public async Task TrainingAccuracy_ShouldBeAtLeastAsGood_AsTestAccuracy()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);
        var (testX, testY) = GenerateData(TestSamples, Features, NumClasses, rng);

        model.Train(ToT(trainX), ToT(trainY));
        var trainPred = ToD(model.Predict(ToT(trainX)));
        var testPred = ToD(model.Predict(ToT(testX)));

        double trainAcc = ModelTestHelpers.CalculateAccuracy(trainY, trainPred);
        double testAcc = ModelTestHelpers.CalculateAccuracy(testY, testPred);

        // Training accuracy should be ≥ test accuracy (allow small margin for stochastic models)
        Assert.True(trainAcc >= testAcc - 0.15,
            $"Training accuracy ({trainAcc:F4}) is much worse than test accuracy ({testAcc:F4}). " +
            "Model may not be fitting training data correctly.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: More Data → Better or Equal Accuracy
    // =====================================================

    [ScaledFact(60000)]
    public async Task MoreData_ShouldNotDegrade_Accuracy()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng1 = ModelTestHelpers.CreateSeededRandom(42);
        var model1 = CreateModel();
        var (trainX1, trainY1) = GenerateData(30, Features, NumClasses, rng1);

        var rng2 = ModelTestHelpers.CreateSeededRandom(42);
        var model2 = CreateModel();
        var (trainX2, trainY2) = GenerateData(150, Features, NumClasses, rng2);

        var rngTest = ModelTestHelpers.CreateSeededRandom(99);
        var (testX, testY) = GenerateData(50, Features, NumClasses, rngTest);

        model1.Train(ToT(trainX1), ToT(trainY1));
        model2.Train(ToT(trainX2), ToT(trainY2));

        var pred1 = ToD(model1.Predict(ToT(testX)));
        var pred2 = ToD(model2.Predict(ToT(testX)));

        double acc1 = ModelTestHelpers.CalculateAccuracy(testY, pred1);
        double acc2 = ModelTestHelpers.CalculateAccuracy(testY, pred2);

        Assert.True(acc2 >= acc1 - 0.15,
            $"5x more data made accuracy worse: acc(30)={acc1:F4}, acc(150)={acc2:F4}. " +
            "Model may not be correctly learning from additional data.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Irrelevant Feature Should Not Help
    // =====================================================

    [ScaledFact(60000)]
    public async Task IrrelevantFeature_ShouldNotImprove_Accuracy()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng1 = ModelTestHelpers.CreateSeededRandom(42);
        var rng2 = ModelTestHelpers.CreateSeededRandom(42);
        var model1 = CreateModel();
        var model2 = CreateModel();

        // Both models use the SAME number of features to avoid different parameter
        // vector sizes that can cause issues with optimizers in parallel execution.
        // Model1 trains on real features, model2 on real features + 1 noise column.
        var (trainX_real, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng1);
        var (testX_real, testY) = GenerateData(TestSamples, Features, NumClasses, rng2);

        var rngNoise = ModelTestHelpers.CreateSeededRandom(77);
        var trainX_noisy = ModelTestHelpers.AddNoiseFeature(trainX_real, rngNoise);
        var testX_noisy = ModelTestHelpers.AddNoiseFeature(testX_real, rngNoise);

        model1.Train(ToT(trainX_real), ToT(trainY));
        model2.Train(ToT(trainX_noisy), ToT(trainY));

        var pred1 = ToD(model1.Predict(ToT(testX_real)));
        var pred2 = ToD(model2.Predict(ToT(testX_noisy)));

        double accClean = ModelTestHelpers.CalculateAccuracy(testY, pred1);
        double accNoisy = ModelTestHelpers.CalculateAccuracy(testY, pred2);

        Assert.True(accNoisy <= accClean + 0.25,
            $"Adding noise feature improved accuracy by >{(accNoisy - accClean)*100:F1}%: " +
            $"clean={accClean:F4}, noisy={accNoisy:F4}. Model may be overfitting to noise.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Each Class Predicted At Least Once
    // On balanced data with well-separated clusters, the model should
    // predict every class at least once. If it doesn't, it has collapsed
    // to always predicting one class (a common bug).
    // =====================================================

    [ScaledFact(60000)]
    public async Task AllClasses_ShouldBePredicted_OnBalancedData()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);
        var (testX, _) = GenerateData(60, Features, NumClasses, rng);

        model.Train(ToT(trainX), ToT(trainY));
        var predictions = ToD(model.Predict(ToT(testX)));

        var predictedClasses = new HashSet<int>();
        for (int i = 0; i < predictions.Length; i++)
            predictedClasses.Add((int)Math.Round(predictions[i]));

        Assert.True(predictedClasses.Count >= NumClasses,
            $"Only predicted {predictedClasses.Count}/{NumClasses} classes: {{{string.Join(",", predictedClasses)}}}. " +
            "Model may have collapsed to predicting a single class.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Confusion Matrix Diagonal Dominance
    // For separable data, the confusion matrix diagonal should dominate.
    // Most predictions for class c should actually be class c.
    // =====================================================

    [ScaledFact(60000)]
    public async Task ConfusionMatrix_ShouldBeDiagonalDominant()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);
        var (testX, testY) = GenerateData(60, Features, NumClasses, rng);

        model.Train(ToT(trainX), ToT(trainY));
        var predictions = ToD(model.Predict(ToT(testX)));

        // Build confusion matrix
        var cm = new int[NumClasses, NumClasses];
        for (int i = 0; i < predictions.Length; i++)
        {
            int actual = (int)Math.Round(testY[i]);
            int predicted = (int)Math.Round(predictions[i]);
            if (actual >= 0 && actual < NumClasses && predicted >= 0 && predicted < NumClasses)
                cm[actual, predicted]++;
        }

        // Check diagonal dominance: for each class, correct > total errors for that class
        for (int c = 0; c < NumClasses; c++)
        {
            int rowTotal = 0;
            for (int j = 0; j < NumClasses; j++)
                rowTotal += cm[c, j];

            if (rowTotal > 0)
            {
                double classPrecision = (double)cm[c, c] / rowTotal;
                Assert.True(classPrecision > 0.5,
                    $"Class {c}: precision = {classPrecision:F4} (correct={cm[c, c]}, total={rowTotal}). " +
                    "Confusion matrix is not diagonal-dominant for separable data.");
            }
        }
    }

    // =====================================================
    // DETERMINISM + OUTPUT SHAPE + CLONE + METADATA (basic contracts)
    // =====================================================

    [ScaledFact(60000)]
    public async Task Predict_ShouldBeDeterministic()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);
        var (testX, _) = GenerateData(TestSamples, Features, NumClasses, rng);

        model.Train(ToT(trainX), ToT(trainY));
        var pred1 = ToD(model.Predict(ToT(testX)));
        var pred2 = ToD(model.Predict(ToT(testX)));

        for (int i = 0; i < pred1.Length; i++)
            Assert.Equal(pred1[i], pred2[i]);
    }

    [ScaledFact(60000)]
    public async Task OutputDimension_ShouldMatchInputRows()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);
        var (testX, _) = GenerateData(TestSamples, Features, NumClasses, rng);

        model.Train(ToT(trainX), ToT(trainY));
        Assert.Equal(TestSamples, model.Predict(ToT(testX)).Length);
    }

    [ScaledFact(60000)]
    public async Task Clone_ShouldProduceIdenticalPredictions()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);
        var (testX, _) = GenerateData(TestSamples, Features, NumClasses, rng);

        model.Train(ToT(trainX), ToT(trainY));
        var cloned = model.Clone();
        var pred1 = ToD(model.Predict(ToT(testX)));
        var pred2 = ToD(cloned.Predict(ToT(testX)));

        for (int i = 0; i < pred1.Length; i++)
            Assert.Equal(pred1[i], pred2[i]);
    }

    [ScaledFact(60000)]
    public async Task Metadata_ShouldExistAfterTraining()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);

        model.Train(ToT(trainX), ToT(trainY));
        Assert.NotNull(model.GetModelMetadata());
    }

    [ScaledFact(60000)]
    public async Task Parameters_ShouldBeNonEmpty_AfterTraining()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();

        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);

        model.Train(ToT(trainX), ToT(trainY));
        if (model is not IParameterizable<T, Matrix<T>, Vector<T>> paramModel)
        {
            // Tree/ensemble classifiers don't implement IParameterizable — skip
            return;
        }

        if (!paramModel.SupportsParameterInitialization)
        {
            // A non-initializable surface can still contain fitted persistent state
            // or generated child-component state. It is not an optimizer parameter
            // surface, so this learnable-parameter assertion does not apply.
            return;
        }

        Assert.True(paramModel.GetParameters().Length > 0, "Trained classifier should have learnable parameters.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Binary Threshold Sensitivity
    // For 2-class problems, slightly different decision boundaries should
    // flip at least some predictions. A model that never changes its
    // predictions regardless of data variation has a degenerate decision function.
    // =====================================================

    [ScaledFact(60000)]
    public async Task BinaryThreshold_Sensitivity()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        if (NumClasses != 2) return;

        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, 2, rng);

        model.Train(ToT(trainX), ToT(trainY));
        var predictions = ToD(model.Predict(ToT(trainX)));

        if (ModelTestHelpers.AllFinite(predictions))
        {
            // Check that both classes are predicted
            bool hasClass0 = false, hasClass1 = false;
            for (int i = 0; i < predictions.Length; i++)
            {
                if (Math.Round(predictions[i]) < 0.5) hasClass0 = true;
                else hasClass1 = true;
            }
            Assert.True(hasClass0 && hasClass1,
                "Binary classifier predicts only one class — decision boundary may be degenerate.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Class Prior Sensitivity
    // Training on imbalanced data (90/10) should produce more majority
    // predictions than training on balanced data (50/50).
    // =====================================================

    [ScaledFact(60000)]
    public async Task ClassPrior_Sensitivity()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        if (NumClasses != 2) return;

        var rng1 = ModelTestHelpers.CreateSeededRandom(42);
        var rng2 = ModelTestHelpers.CreateSeededRandom(42);
        var model1 = CreateModel();
        var model2 = CreateModel();

        // Balanced: 50/50
        var (balX, balY) = GenerateData(TrainSamples, Features, 2, rng1);

        // Imbalanced: 90/10 (replicate class 0)
        var imbX = new Matrix<double>(TrainSamples, Features);
        var imbY = new Vector<double>(TrainSamples);
        int majorityCount = (int)(TrainSamples * 0.9);
        for (int i = 0; i < TrainSamples; i++)
        {
            for (int j = 0; j < Features; j++)
                imbX[i, j] = rng2.NextDouble() * 4.0 + (i < majorityCount ? 0.0 : 8.0);
            imbY[i] = i < majorityCount ? 0.0 : 1.0;
        }

        model1.Train(ToT(balX), ToT(balY));
        model2.Train(ToT(imbX), ToT(imbY));

        var testX = new Matrix<double>(20, Features);
        for (int i = 0; i < 20; i++)
            for (int j = 0; j < Features; j++)
                testX[i, j] = rng1.NextDouble() * 10.0;

        var pred1 = ToD(model1.Predict(ToT(testX)));
        var pred2 = ToD(model2.Predict(ToT(testX)));

        if (ModelTestHelpers.AllFinite(pred1) && ModelTestHelpers.AllFinite(pred2))
        {
            int majority1 = 0, majority2 = 0;
            for (int i = 0; i < pred1.Length; i++)
                if (Math.Round(pred1[i]) < 0.5) majority1++;
            for (int i = 0; i < pred2.Length; i++)
                if (Math.Round(pred2[i]) < 0.5) majority2++;

            // Imbalanced model should predict more class-0 than balanced
            Assert.True(majority2 >= majority1 - 5,
                $"Imbalanced model predicts {majority2} class-0 vs balanced {majority1}. " +
                "Classifier may not be sensitive to class priors.");
        }
    }

    // =====================================================
    // INTEGRATION: Builder Pipeline
    // =====================================================

    [ScaledFact(60000)]
    public async Task Builder_ShouldProduceResult()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);
        var loader = AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(ToT(trainX), ToT(trainY));

        var result = new AiDotNet.AiModelBuilder<T, Matrix<T>, Vector<T>>()
            .ConfigureDataLoader(loader)
            .ConfigureModel(CreateModel())
            .BuildAsync()
            .GetAwaiter()
            .GetResult();

        Assert.NotNull(result);
    }

    [ScaledFact(60000)]
    public async Task Builder_AccuracyShouldBeatChance()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);
        var (testX, testY) = GenerateData(TestSamples, Features, NumClasses, rng);
        var loader = AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(ToT(trainX), ToT(trainY));

        var result = new AiDotNet.AiModelBuilder<T, Matrix<T>, Vector<T>>()
            .ConfigureDataLoader(loader)
            .ConfigureModel(CreateModel())
            .BuildAsync()
            .GetAwaiter()
            .GetResult();

        var predictions = ToD(result.Predict(ToT(testX)));
        double accuracy = ModelTestHelpers.CalculateAccuracy(testY, predictions);
        Assert.True(accuracy > 1.0 / NumClasses,
            $"Builder pipeline accuracy = {accuracy:F4}, chance = {1.0 / NumClasses:F4}.");
    }

    // =====================================================
    // PAPER FIDELITY: Learns A Toy Task
    // Two well-separated Gaussian blobs per class (spacing 4, sigma 0.5) are solvable by any
    // classifier that learns at all. The accuracy floor (90%) is far above chance (1/K), and a
    // probabilistic classifier must also bring its held-out cross-entropy below the uniform
    // predictor's ln K, so a model that ranks the classes correctly but never moves its
    // probabilities still fails. Failures known when this check was introduced are listed in
    // RuntimeFidelityBaseline.ToyTaskFailures.
    // =====================================================

    // =====================================================
    // INVARIANT: More Than Two Classes
    // Every other test here runs at NumClasses, which is 2 for almost every fixture, so a classifier
    // that fits one binary decision whatever the labels hold passed the whole family: the support
    // vector classifiers scored 0.667 on a three-class problem (one class never predicted) and
    // RidgeClassifier fitted "last class against the rest". Three well-separated classes must all be
    // learned, or the model must say it handles two.
    // =====================================================

    /// <summary>
    /// Whether <see cref="ThreeClasses_ShouldAllBeLearned_OrRefusedClearly"/> applies. Override to false only for a
    /// family whose labels are not one of several exclusive classes (ordinal ranks, label sets), and say why there.
    /// </summary>
    protected virtual bool SingleLabelMultiClassApplies => true;

    /// <summary>
    /// Three classes at the corners of a triangle, each a tight cluster of positive values, the classes also
    /// rising in level from the first to the last. Every kind of classifier here has something to separate them
    /// by: a one-vs-rest linear one has a plane for each class (three classes on a line have none for the middle
    /// one), an ordinal one has the order, and one that reads a row as a series has the level. Every single
    /// feature separates all three classes by itself, since a forest may hand a tree only one of them.
    /// </summary>
    protected virtual (Matrix<double> X, Vector<double> Y) GenerateThreeClassData(int samples, int features, Random rng)
    {
        const int classes = 3;
        var x = new Matrix<double>(samples, features);
        var y = new Vector<double>(samples);
        for (int i = 0; i < samples; i++)
        {
            int label = i % classes;
            for (int j = 0; j < features; j++)
            {
                double center = 1.0 + 4.0 * label + (j % classes == label ? 2.0 : 0.0);
                x[i, j] = Math.Max(0.0, center + ModelTestHelpers.NextGaussian(rng) * 0.4);
            }

            y[i] = label;
        }

        return (x, y);
    }

    [ScaledFact(120000)]
    public async Task ThreeClasses_ShouldAllBeLearned_OrRefusedClearly()
    {
        await Task.Yield();
        if (!SingleLabelMultiClassApplies) return;
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        int features = Math.Max(Features, 3);
        var (trainX, trainY) = GenerateThreeClassData(TrainSamples, features, rng);
        var (testX, testY) = GenerateThreeClassData(60, features, rng);

        try
        {
            model.Train(ToT(trainX), ToT(trainY));
        }
        catch (Exception ex) when (ex is NotSupportedException or ArgumentException or InvalidOperationException)
        {
            // A model for two classes may refuse three, but it has to say that is why.
            Assert.True(
                ex.Message.IndexOf("class", StringComparison.OrdinalIgnoreCase) >= 0,
                $"Training on three classes threw {ex.GetType().Name} without naming the classes as the reason: {ex.Message}");
            return;
        }

        var predictions = ToD(model.Predict(ToT(testX)));
        var predicted = new HashSet<int>();
        for (int i = 0; i < predictions.Length; i++) predicted.Add((int)Math.Round(predictions[i]));
        double accuracy = ModelTestHelpers.CalculateAccuracy(testY, predictions);

        Assert.True(predicted.Count >= 3,
            $"Trained on three classes, predicted {predicted.Count}: {{{string.Join(",", predicted)}}}. " +
            "The model fits fewer classes than its labels hold and does not say so.");
        Assert.True(accuracy >= 0.8,
            $"Accuracy {accuracy:F3} on three well-separated classes is below 0.8.");
    }

    /// <summary>Accuracy a classifier must reach on the separable-blobs toy task.</summary>
    protected virtual double ToyTaskAccuracyFloor => 0.9;

    [ScaledSkippableFact(BaseTimeoutMilliseconds = 60000)]
    [Trait("Category", "PaperFidelity")]
    public async Task LearnsToyTask_SeparableBlobs()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        using var model = CreateModel();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);
        var (testX, testY) = GenerateData(TestSamples, Features, NumClasses, rng);

        model.Train(ToT(trainX), ToT(trainY));
        var predictions = ToD(model.Predict(ToT(testX)));
        double accuracy = ModelTestHelpers.CalculateAccuracy(testY, predictions);
        double chance = 1.0 / NumClasses;

        double? crossEntropy = null;
        double uniformCrossEntropy = Math.Log(NumClasses);
        if (model is IProbabilisticClassifier<T> probabilistic)
        {
            var probabilities = probabilistic.PredictProbabilities(ToT(testX));
            double total = 0.0;
            for (int i = 0; i < testY.Length; i++)
            {
                int label = (int)Math.Round(testY[i]);
                double p = label >= 0 && label < probabilities.Columns
                    ? NumOps.ToDouble(probabilities[i, label])
                    : 0.0;
                total -= Math.Log(Math.Max(p, 1e-12));
            }

            crossEntropy = total / testY.Length;
        }

        bool learned = accuracy >= ToyTaskAccuracyFloor
            && (crossEntropy is null || crossEntropy.Value < uniformCrossEntropy);
        RuntimeFidelityBaseline.EnforceToyTask(GetType(), model.GetType(), nameof(LearnsToyTask_SeparableBlobs), learned,
            $"On {NumClasses} separable Gaussian blobs the classifier reached accuracy {accuracy:F4} (chance {chance:F4}, "
            + $"required >= {ToyTaskAccuracyFloor:F2})"
            + (crossEntropy is null
                ? "."
                : $" and held-out cross-entropy {crossEntropy.Value:F4} (uniform predictor {uniformCrossEntropy:F4}, required below it)."));
    }

    // =====================================================
    // PAPER FIDELITY: Option Sensitivity
    // Called by the scaffold generator's per-option theory. Perturbs one options property and
    // requires the fitted classifier to change. See OptionSensitivityHarness.
    // =====================================================

    /// <summary>
    /// Asserts that perturbing <paramref name="option"/> on this fixture's options changes the
    /// classifier's parameters or its held-out predictions after fitting.
    /// </summary>
    /// <param name="option">The options property to perturb.</param>
    protected void AssertOptionChangesObservableBehaviour(string option)
    {
        // No TensorArena: it pins every buffer until disposal, and this check builds, observes and trains a
        // control plus every candidate. Under one arena OpenSora held ~10 GB of attention tiles that gradient
        // checkpointing should have freed, and its GuidanceScale check ran out of memory on the 16 GB runner.
        var rng = ModelTestHelpers.CreateSeededRandom();
        var (trainX, trainY) = GenerateData(TrainSamples, Features, NumClasses, rng);
        var (testX, _) = GenerateData(TestSamples, Features, NumClasses, rng);

        // Balanced class weights are n / (K n_c), exactly 1 on equal-sized classes, so the class-weight switch is
        // probed on a 3:1 imbalanced subset where it must reweight the loss.
        if (string.Equals(option, "UseClassWeights", StringComparison.Ordinal))
            (trainX, trainY) = SubsampleToImbalance(trainX, trainY);

        var x = ToT(trainX);
        var y = ToT(trainY);
        var probeX = ToT(testX);

        // Domain-adaptive classifiers align the source to an unlabeled target domain; their alignment options act only
        // when one is supplied, so the probe trains every candidate with a shifted copy of the source inputs as target.
        var targetX = ToT(ShiftedTargetDomain(trainX));

        var probe = new OptionSensitivityProbe<IFullModel<T, Matrix<T>, Vector<T>>>(
            CreateModel,
            model => ObserveClassifier(model, probeX),
            model =>
            {
                if (model is AiDotNet.TransferLearning.DomainAdaptation.IDomainAdaptiveClassifier<T> adaptive)
                    adaptive.SetTargetDomainData(targetX);
                model.Train(x, y);
            });
        OptionSensitivityHarness.AssertChangesObservableBehaviour(GetType(), option, probe);
    }

    /// <summary>
    /// Keeps every class-0 row and one row in three of every other class, giving a 3:1 class imbalance.
    /// </summary>
    private static (Matrix<double> X, Vector<double> Y) SubsampleToImbalance(Matrix<double> x, Vector<double> y)
    {
        var kept = new List<int>();
        var seenPerClass = new Dictionary<int, int>();
        for (int i = 0; i < y.Length; i++)
        {
            int label = (int)Math.Round(y[i]);
            seenPerClass.TryGetValue(label, out int seen);
            seenPerClass[label] = seen + 1;
            if (label == 0 || seen % 3 == 0)
                kept.Add(i);
        }

        var subX = new Matrix<double>(kept.Count, x.Columns);
        var subY = new Vector<double>(kept.Count);
        for (int r = 0; r < kept.Count; r++)
        {
            for (int c = 0; c < x.Columns; c++)
                subX[r, c] = x[kept[r], c];
            subY[r] = y[kept[r]];
        }

        return (subX, subY);
    }

    /// <summary>
    /// A covariate-shifted copy of the source inputs: each feature is offset by one source standard deviation
    /// and scaled by 1.5 about its mean, so both the first and second moments differ from the source.
    /// </summary>
    private static Matrix<double> ShiftedTargetDomain(Matrix<double> source)
    {
        var target = new Matrix<double>(source.Rows, source.Columns);
        for (int c = 0; c < source.Columns; c++)
        {
            double mean = 0.0;
            for (int r = 0; r < source.Rows; r++) mean += source[r, c];
            mean /= Math.Max(1, source.Rows);
            double variance = 0.0;
            for (int r = 0; r < source.Rows; r++) variance += (source[r, c] - mean) * (source[r, c] - mean);
            double std = Math.Sqrt(variance / Math.Max(1, source.Rows - 1));
            for (int r = 0; r < source.Rows; r++)
                target[r, c] = mean + std + 1.5 * (source[r, c] - mean);
        }

        return target;
    }

    /// <summary>
    /// Fingerprints a classifier's parameters and its predictions on a fixed input. An unfitted
    /// classical model refuses both, so the refusal itself is the (identical) fingerprint until training.
    /// </summary>
    private static long ObserveClassifier(IFullModel<T, Matrix<T>, Vector<T>> model, Matrix<T> probeX)
    {
        long parameters;
        try
        {
            var vector = model.GetParameters();
            parameters = OptionSensitivityHarness.Fingerprint(Enumerable.Range(0, vector.Length).Select(i => NumOps.ToDouble(vector[i])));
        }
        catch (InvalidOperationException)
        {
            parameters = -1;
        }

        long outputs;
        try
        {
            var predictions = model.Predict(probeX);
            outputs = OptionSensitivityHarness.Fingerprint(Enumerable.Range(0, predictions.Length).Select(i => NumOps.ToDouble(predictions[i])));
        }
        catch (InvalidOperationException)
        {
            outputs = -1;
        }

        return OptionSensitivityHarness.Combine(parameters, outputs);
    }
}

/// <summary>Double-precision compatibility shim for existing classification fixtures.</summary>
public abstract class ClassificationModelTestBase : ClassificationModelTestBase<double> { }
