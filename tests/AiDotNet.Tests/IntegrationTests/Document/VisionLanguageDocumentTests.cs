using AiDotNet.Document;
using AiDotNet.Document.Options;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Document.VisionLanguage;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Helpers;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.Document;

/// <summary>
/// Integration tests for vision-language document models.
/// </summary>
public class VisionLanguageDocumentTests
{
    private static NeuralNetworkArchitecture<double> CreateArchitecture(int imageSize = 64)
    {
        return new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: imageSize,
            inputWidth: imageSize,
            inputDepth: 3,
            outputSize: 16);
    }

    private static Tensor<double> CreateSmallImage(int size = 64)
    {
        int totalSize = 1 * 3 * size * size;
        var data = new Vector<double>(totalSize);
        for (int i = 0; i < totalSize; i++)
            data[i] = 0.5;
        return new Tensor<double>(new[] { 1, 3, size, size }, data);
    }

    #region DocOwl Tests

    [Fact(Timeout = 120000)]
    public async Task DocOwl_NativeConstruction_Succeeds()
    {
        var arch = CreateArchitecture();
        using var model = new DocOwl<double>(arch, options: SmallDocOwlOptions());
        Assert.NotNull(model);
    }

    [Fact(Timeout = 120000)]
    public async Task DocOwl_Predict_ReturnsOutput()
    {
        var arch = CreateArchitecture();
        using var model = new DocOwl<double>(arch, options: SmallDocOwlOptions());
        using var input = CreateSmallImage();
        using var output = model.Predict(input);
        Assert.NotNull(output);
        Assert.True(output.Shape.Length > 0, "Output should have non-empty shape");
        Assert.True(output.Shape[0] > 0, "Output first dimension should be positive");
    }

    private static DocOwl<double> CreateSmallDocOwl()
        => new DocOwl<double>(CreateArchitecture(imageSize: 64), options: SmallDocOwlOptions());

    // The model keeps every size it is given, so a small test model names its own.
    private static DocOwlOptions SmallDocOwlOptions() => new()
    {
        ImageSize = 64, MaxSequenceLength = 64, VisionDim = 32, LanguageDim = 32, VisionLayers = 1, LanguageLayers = 1,
        NumHeads = 4, VisionNumHeads = 4, VocabSize = 64,
    };

    [Fact]
    public void DocOwl_KeepsSettingsThatEqualTheDefaults_AndNamesASizeThatDoesNotFit()
    {
        var options = SmallDocOwlOptions();
        options.MaxSequenceLength = 2048; // the default, set on purpose
        string before = OptionsText.Of(options);
        using var model = new DocOwl<double>(CreateArchitecture(), options: options);
        Assert.Equal(before, OptionsText.Of(options));
        Assert.Equal(2048, model.MaxSequenceLength);

        DocOwlOptions With(int imageSize, int sequence)
        {
            var changed = SmallDocOwlOptions();
            changed.ImageSize = imageSize;
            changed.MaxSequenceLength = sequence;
            return changed;
        }
        Assert.Contains("at least one", Assert.Throws<ArgumentException>(() => new DocOwl<double>(CreateArchitecture(), With(13, 64))).Message);
        Assert.Contains("MaxSequenceLength (64)", Assert.Throws<ArgumentException>(() => new DocOwl<double>(CreateArchitecture(), With(126, 64))).Message);
        using var fits = new DocOwl<double>(CreateArchitecture(), With(112, 64));
    }

    /// <summary>
    /// Version 0.236.1 reduced a DocOwl with an image of at most 64 pixels to a small model without notice. Such a file
    /// brings its real sizes with it and answers as that version did, whatever model it is loaded into.
    /// </summary>
    [Fact]
    public void DocOwl_AFileOfAModelThatWasReducedWithoutNotice_KeepsItsSizesAndAnswers()
    {
        var saved = Newtonsoft.Json.Linq.JObject.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory,
            "UnitTests", "VisionLanguage", "ReferenceData", "docowl_0_236_1.json")));
        float[] Values(string name) => (saved[name] ?? throw new InvalidDataException(name)).ToObject<float[]>() ?? [];
        using var model = new DocOwl<float>(new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputHeight: 28, inputWidth: 28, inputDepth: 3, outputSize: 16),
            options: SmallDocOwlOptions());
        model.Deserialize(Convert.FromBase64String((string?)saved["file"] ?? throw new InvalidDataException("file")));

        var image = new Tensor<float>(new[] { 1, 3, 28, 28 }, new Vector<float>(
            Enumerable.Range(0, 3 * 28 * 28).Select(i => (i % 11) / 11f).ToArray()));
        var tokens = new Tensor<float>(new[] { 4 }, new Vector<float>(new[] { 3f, 250f, 7f, 90f }));
        void Check(DocOwl<float> loaded)
        {
            Assert.Equal((16, 16, 4, 28, 64), (loaded.VisionDim, loaded.LanguageDim, loaded.VisionNumHeads, loaded.ImageSize, loaded.MaxSequenceLength));
            var own = Assert.IsType<DocOwlOptions>(loaded.GetOptions());
            Assert.Equal((2, 2, 4, 256), (own.VisionLayers, own.LanguageLayers, own.NumHeads, own.VocabSize));
            loaded.SetTrainingMode(false);
            Same(Values("image"), loaded.Predict(image).ToArray());
            Same(Values("imageAndText"), loaded.Predict(image, tokens).ToArray());
        }
        static void Same(float[] expected, float[] actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++) Assert.True(Math.Abs(expected[i] - actual[i]) < 1e-4f, $"value {i}: {expected[i]} before, {actual[i]} now");
        }

        Check(model);
        using var copy = Assert.IsType<DocOwl<float>>(model.DeepCopy());
        Check(copy);
    }

    private static Tensor<double> CreateTokenIds(int count, int offset = 0, int vocab = 64)
    {
        var data = new Vector<double>(count);
        for (int i = 0; i < count; i++) data[i] = (i + offset) % vocab;
        return new Tensor<double>(new[] { count }, data);
    }

    /// <summary>
    /// DocOwl's text decoder had no token embedding, so only projected visual tokens ever reached it
    /// and _languageEmbeddings sat dead. Different text with the same image must now move the output.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task DocOwl_TextTokens_ChangeTheOutput()
    {
        await Task.Yield();
        using var model = CreateSmallDocOwl();
        model.SetTrainingMode(false);
        using var image = CreateSmallImage(64);

        using var imageOnly = model.Predict(image);
        // Genuinely different sequences. An earlier version varied only the vocab bound, which for
        // six tokens produced the SAME ids both times and made the assertion unfalsifiable.
        using var tokensA = CreateTokenIds(6, offset: 0);
        using var tokensB = CreateTokenIds(6, offset: 17);
        using var withTextA = model.Predict(image, tokensA);
        using var withTextB = model.Predict(image, tokensB);

        Assert.NotNull(imageOnly);
        Assert.True(Differs(withTextA, withTextB),
            "Two different token sequences over the same image gave identical output, so the text " +
            "tokens are not reaching DocOwl's decoder.");
    }

    /// <summary>
    /// The point of routing the second modality through the ordinary forward rather than a
    /// NoGradScope side door: training must actually see it. Every per-model EncodeMultimodal in
    /// this family opens a NoGradScope, which is why LiLT's layout stream could never be trained.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task DocOwl_TrainingWithText_ChangesParameters()
    {
        await Task.Yield();
        using var model = CreateSmallDocOwl();
        using var image = CreateSmallImage(64);
        using var tokens = CreateTokenIds(6);

        model.SetTrainingMode(false);

        // Run one forward BEFORE snapshotting. The token table allocates lazily, so a count taken
        // first is short by its size and the comparison below would report a length change rather
        // than the weight movement it is actually testing.
        using var logits = model.Predict(image, tokens);
        int nonFiniteLogits = logits.ToArray().Count(value => !IsFinite(value));
        Assert.True(nonFiniteLogits == 0,
            $"DocOwl produced {nonFiniteLogits}/{logits.Length} non-finite logits before training.");
        var before = model.Layers[^1].GetParameters().ToArray();
        Assert.True(before.Length > 0,
            "DocOwl's token embedding exposed no parameters after its first multimodal forward.");

        // DocOwl trains with CrossEntropyWithLogitsLoss, so its dense target must contain one
        // probability distribution per position. Adding a scalar to the logits (the old probe)
        // produced an invalid CE target whose gradient could vanish depending on initialization.
        // Select a different class from the current argmax at every position to guarantee a real,
        // well-posed supervised signal without assuming a particular random initialization.
        using var target = CreateContrastingClassTarget(logits);

        var analyticGradients = model.ComputeGradients(image, tokens, target);
        int analyticNonFinite = analyticGradients.Count(value => !IsFinite(value));
        int analyticNonZero = analyticGradients.Count(value => IsFinite(value) && value != 0.0);
        var publishedGradients = model.GetParameterGradients();
        Assert.Equal(analyticGradients.Length, publishedGradients.Length);
        int tokenGradientOffset = publishedGradients.Length - before.Length;
        var tokenGradients = publishedGradients.GetSubVector(tokenGradientOffset, before.Length);
        int tokenNonFinite = tokenGradients.Count(value => !IsFinite(value));
        int tokenNonZero = tokenGradients.Count(value => IsFinite(value) && value != 0.0);
        if (analyticNonFinite > 0 || tokenNonFinite > 0 || tokenNonZero == 0)
        {
            var layerDiagnostics = model.Layers.Select((layer, index) =>
            {
                var layerGradients = (layer as AiDotNet.NeuralNetworks.Layers.LayerBase<double>)?
                    .ScatteredParameterGradients ?? layer.GetParameterGradients();
                int nonFinite = layerGradients.Count(value => !IsFinite(value));
                int nonZero = layerGradients.Count(value => IsFinite(value) && value != 0.0);
                return $"{index}:{layer.GetType().Name}={nonZero} nonzero/{nonFinite} nonfinite/{layerGradients.Length}";
            });
            double maxAbsLogit = logits.ToArray().Max(value => System.Math.Abs(value));
            Assert.Fail(
                $"DocOwl's auxiliary-input gradient is invalid before the optimizer step: " +
                $"loss={model.GetLastLoss():G17}, max |logit|={maxAbsLogit:G17}, " +
                $"all nonzero={analyticNonZero}, all non-finite={analyticNonFinite}/{analyticGradients.Length}, " +
                $"token nonzero={tokenNonZero}, token non-finite={tokenNonFinite}/{tokenGradients.Length}. " +
                string.Join("; ", layerDiagnostics));
        }

        // Exercise the configuration that exposed the shard-only failure. Multi-input training
        // must stay on the eager tape while the compiled cache persists only one input tensor;
        // otherwise it captures a stale auxiliary input and can report a successful no-op step.
        bool compilationWasEnabled = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current.EnableCompilation;
        try
        {
            AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current.EnableCompilation = true;
            model.Train(image, tokens, target);
        }
        finally
        {
            AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current.EnableCompilation = compilationWasEnabled;
        }

        var after = model.Layers[^1].GetParameters().ToArray();
        Assert.Equal(before.Length, after.Length);

        double maxDelta = 0.0;
        int nonFiniteParameters = 0;
        for (int i = 0; i < before.Length; i++)
        {
            if (!IsFinite(after[i]))
                nonFiniteParameters++;
            else
                maxDelta = System.Math.Max(maxDelta, System.Math.Abs(before[i] - after[i]));
        }

        var gradients = model.GetParameterGradients();
        int nonFiniteGradients = 0;
        int nonZeroGradients = 0;
        for (int i = 0; i < gradients.Length; i++)
        {
            if (!IsFinite(gradients[i])) nonFiniteGradients++;
            else if (gradients[i] != 0.0) nonZeroGradients++;
        }

        Assert.True(nonFiniteParameters == 0 && maxDelta > 1e-12,
            "Training through the auxiliary-input overload left every token-embedding parameter " +
            "untouched, so the text path is not on the gradient tape. " +
            $"max |delta|={maxDelta:G17}, non-finite token parameters={nonFiniteParameters}, " +
            $"published nonzero gradients={nonZeroGradients}/{gradients.Length}, " +
            $"non-finite gradients={nonFiniteGradients}.");
    }

    private static Tensor<double> CreateContrastingClassTarget(Tensor<double> logits)
    {
        var shape = logits.Shape.ToArray();
        Assert.True(shape.Length > 0 && shape[^1] > 1,
            $"DocOwl logits must expose a final class axis; got [{string.Join(",", shape)}].");

        int classCount = shape[^1];
        int positionCount = logits.Length / classCount;
        var target = new Tensor<double>(shape);
        for (int position = 0; position < positionCount; position++)
        {
            int offset = position * classCount;
            int argmax = 0;
            for (int classIndex = 1; classIndex < classCount; classIndex++)
            {
                if (logits[offset + classIndex] > logits[offset + argmax])
                    argmax = classIndex;
            }

            target[offset + ((argmax + 1) % classCount)] = 1.0;
        }

        return target;
    }

    private static bool IsFinite(double value)
        => !double.IsNaN(value) && !double.IsInfinity(value);

    private static bool Differs(Tensor<double> a, Tensor<double> b)
    {
        if (a.Length != b.Length) return true;
        for (int i = 0; i < a.Length; i++)
        {
            if (System.Math.Abs(a.Data.Span[i] - b.Data.Span[i]) > 1e-12) return true;
        }

        return false;
    }

    [Fact(Timeout = 120000)]
    public async Task DocOwl_GetModelMetadata_ReturnsValidData()
    {
        var arch = CreateArchitecture();
        using var model = new DocOwl<double>(arch, options: SmallDocOwlOptions());
        var meta = model.GetModelMetadata();
        Assert.Equal("DocOwl", meta.Name);
    }

    #endregion

    #region InfographicVQA Tests

    [Fact(Timeout = 120000)]
    public async Task InfographicVQA_NativeConstruction_Succeeds()
    {
        var arch = CreateArchitecture();
        using var model = new InfographicVQA<double>(arch, options: new InfographicVQAOptions { ImageSize = 64 });
        Assert.NotNull(model);
    }

    [Fact(Timeout = 120000)]
    public async Task InfographicVQA_Predict_ReturnsOutput()
    {
        var arch = CreateArchitecture();
        using var model = new InfographicVQA<double>(arch, options: new InfographicVQAOptions { ImageSize = 64 });
        using var input = CreateSmallImage();
        using var output = model.Predict(input);
        Assert.NotNull(output);
        Assert.True(output.Shape.Length > 0, "Output should have non-empty shape");
        Assert.True(output.Shape[0] > 0, "Output first dimension should be positive");
    }

    [Fact(Timeout = 120000)]
    public async Task InfographicVQA_GetModelMetadata_ReturnsValidData()
    {
        var arch = CreateArchitecture();
        using var model = new InfographicVQA<double>(arch, options: new InfographicVQAOptions { ImageSize = 64 });
        var meta = model.GetModelMetadata();
        Assert.Equal("InfographicVQA", meta.Name);
    }

    #endregion

    #region UDOP Tests

    // The scale these tests have always run at. The model used to rewrite any ImageSize <= 64 options to it
    // silently; that rewrite is gone, so the scale is stated here instead of being hidden in the constructor.
    private static UDOPOptions SmallUdopOptions() => new()
    {
        ImageSize = 64,
        MaxSequenceLength = 64,
        HiddenDim = 64,
        NumEncoderLayers = 2,
        NumDecoderLayers = 2,
        NumHeads = 4,
        KeyValueDim = 16,
        FeedForwardDim = 256,
        VocabSize = 256,
        NumLocationBins = 64
    };

    [Fact(Timeout = 120000)]
    public async Task UDOP_NativeConstruction_Succeeds()
    {
        var arch = CreateArchitecture();
        using var model = new UDOP<double>(arch, options: SmallUdopOptions());
        Assert.NotNull(model);
    }

    [Fact(Timeout = 120000)]
    public async Task UDOP_Predict_ReturnsOutput()
    {
        var arch = CreateArchitecture();
        using var model = new UDOP<double>(arch, options: SmallUdopOptions());
        using var input = CreateSmallImage();
        using var output = model.Predict(input);
        Assert.NotNull(output);
        Assert.True(output.Shape.Length > 0, "Output should have non-empty shape");
        Assert.True(output.Shape[0] > 0, "Output first dimension should be positive");
    }

    [Fact(Timeout = 120000)]
    public async Task UDOP_GetModelMetadata_ReturnsValidData()
    {
        var arch = CreateArchitecture();
        using var model = new UDOP<double>(arch, options: SmallUdopOptions());
        var meta = model.GetModelMetadata();
        Assert.Equal("UDOP", meta.Name);
    }

    #endregion

    #region Cross-Model Tests

    [Fact(Timeout = 120000)]
    public async Task AllVisionLanguageModels_SupportsTraining_InNativeMode()
    {
        // Each model owns pooled buffers, so it is declared under its own using scope before the
        // array is built: if a later constructor throws, the array assignment never completes and a
        // finally-based cleanup would never run, leaking every model already constructed.
        using var docOwl = new DocOwl<double>(CreateArchitecture(), options: SmallDocOwlOptions());
        using var infographicVqa = new InfographicVQA<double>(CreateArchitecture(), options: new InfographicVQAOptions { ImageSize = 64 });
        using var udop = new UDOP<double>(CreateArchitecture(), options: SmallUdopOptions());

        var models = new DocumentNeuralNetworkBase<double>[] { docOwl, infographicVqa, udop };

        foreach (var model in models)
        {
            Assert.True(model.SupportsTraining);
        }
    }

    #endregion
}
