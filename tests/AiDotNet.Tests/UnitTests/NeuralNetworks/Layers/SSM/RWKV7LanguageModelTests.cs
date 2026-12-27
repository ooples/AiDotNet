using AiDotNet.Enums;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.Tensors;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers.SSM;

/// <summary>
/// Tests for <see cref="RWKV7Block{T}"/> and <see cref="RWKV7LanguageModel{T}"/>.
/// Validates RWKV-7 "Goose" architecture: WKV-7 dynamic state evolution, SiLU channel mixing,
/// group normalization, parallel training, sequential generation, and parameter management.
/// </summary>
public class RWKV7LanguageModelTests
{
    public RWKV7LanguageModelTests()
    {
        // Keep focused .NET Framework runs independent of other test classes.
        TestModuleInitializer.EnsureInitialized();
    }

    private static NeuralNetworkArchitecture<float> CreateArch(int vocabSize = 100)
    {
        return new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.TextGeneration,
            inputSize: vocabSize,
            outputSize: vocabSize);
    }

    private static NeuralNetworkArchitecture<double> CreateDoubleArch(int vocabSize = 20)
    {
        return new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.TextGeneration,
            inputSize: vocabSize,
            outputSize: vocabSize);
    }

    #region RWKV7Block Constructor Tests

    [Fact(Timeout = 120000)]
    public async Task Block_Constructor_ValidParameters_CreatesBlock()
    {
        var block = new RWKV7Block<float>(
            sequenceLength: 16, modelDimension: 32, numHeads: 4);

        Assert.Equal(32, block.ModelDimension);
        Assert.Equal(4, block.NumHeads);
        Assert.Equal(8, block.HeadDimension);
        Assert.True(block.ParameterCount > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task Block_Constructor_ThrowsWhenSequenceLengthNotPositive()
    {
        Assert.Throws<ArgumentException>(() =>
            new RWKV7Block<float>(sequenceLength: 0, modelDimension: 32, numHeads: 4));
    }

    [Fact(Timeout = 120000)]
    public async Task Block_Constructor_ThrowsWhenModelDimensionNotPositive()
    {
        Assert.Throws<ArgumentException>(() =>
            new RWKV7Block<float>(sequenceLength: 16, modelDimension: 0, numHeads: 4));
    }

    [Fact(Timeout = 120000)]
    public async Task Block_Constructor_ThrowsWhenNumHeadsNotPositive()
    {
        Assert.Throws<ArgumentException>(() =>
            new RWKV7Block<float>(sequenceLength: 16, modelDimension: 32, numHeads: 0));
    }

    [Fact(Timeout = 120000)]
    public async Task Block_Constructor_ThrowsWhenDimensionNotDivisibleByHeads()
    {
        Assert.Throws<ArgumentException>(() =>
            new RWKV7Block<float>(sequenceLength: 16, modelDimension: 33, numHeads: 4));
    }

    [Fact(Timeout = 120000)]
    public async Task Block_SupportsTraining_ReturnsTrue()
    {
        var block = new RWKV7Block<float>(16, 32, 4);
        Assert.True(block.SupportsTraining);
    }

    [Fact(Timeout = 120000)]
    public async Task Block_FFNDimension_MatchesMultiplier()
    {
        var block = new RWKV7Block<float>(16, 32, 4, ffnMultiplier: 3.5);
        Assert.Equal((int)(32 * 3.5), block.FFNDimension);
    }

    #endregion

    #region RWKV7Block Forward Tests

    [Fact(Timeout = 120000)]
    public async Task Block_Forward_3D_ProducesCorrectShape()
    {
        int batchSize = 2;
        int seqLen = 4;
        int modelDim = 32;

        var block = new RWKV7Block<float>(seqLen, modelDim, numHeads: 4);
        var input = CreateRandomTensor(new[] { batchSize, seqLen, modelDim });
        var output = block.Forward(input);

        Assert.Equal(new[] { batchSize, seqLen, modelDim }, output.Shape.ToArray());
        Assert.False(ContainsNaN(output));
    }

    [Fact(Timeout = 120000)]
    public async Task Block_Forward_2D_ProducesCorrectShape()
    {
        int seqLen = 4;
        int modelDim = 32;

        var block = new RWKV7Block<float>(seqLen, modelDim, numHeads: 4);
        var input = CreateRandomTensor(new[] { seqLen, modelDim });
        var output = block.Forward(input);

        Assert.Equal(new[] { seqLen, modelDim }, output.Shape.ToArray());
        Assert.False(ContainsNaN(output));
    }

    [Fact(Timeout = 120000)]
    public async Task Block_Forward_ProducesNonTrivialOutput()
    {
        var block = new RWKV7Block<float>(4, 16, 2);
        var input = CreateRandomTensor(new[] { 1, 4, 16 });
        var output = block.Forward(input);

        var arr = output.ToArray();
        bool hasVariation = false;
        for (int i = 1; i < Math.Min(arr.Length, 100); i++)
        {
            if (MathF.Abs(arr[i] - arr[0]) > 1e-8f)
            {
                hasVariation = true;
                break;
            }
        }
        Assert.True(hasVariation, "Block output should have variation");
    }

    #endregion

    #region RWKV7Block Backward Tests




    #endregion

    #region RWKV7Block Parameter Management

    [Fact(Timeout = 120000)]
    public async Task Block_GetSetParameters_RoundTrip()
    {
        var block = new RWKV7Block<float>(4, 32, 4);
        var params1 = block.GetParameters();
        Assert.True(params1.Length > 0);
        Assert.Equal(block.ParameterCount, params1.Length);

        block.SetParameters(params1);
        var params2 = block.GetParameters();

        for (int i = 0; i < params1.Length; i++)
            Assert.Equal(params1[i], params2[i]);
    }

    [Fact(Timeout = 120000)]
    public async Task Block_SetParameters_ThrowsOnWrongLength()
    {
        var block = new RWKV7Block<float>(4, 32, 4);
        Assert.Throws<ArgumentException>(() => block.SetParameters(new Vector<float>(10)));
    }

    [Fact(Timeout = 120000)]
    public async Task Block_GetMetadata_ContainsRWKV7()
    {
        var block = new RWKV7Block<float>(4, 32, 4);
        var metadata = block.GetMetadata();

        Assert.True(metadata.ContainsKey("Architecture"));
        Assert.Equal("RWKV-7", metadata["Architecture"]);
        Assert.Equal("32", metadata["ModelDimension"]);
        Assert.Equal("4", metadata["NumHeads"]);
    }

    #endregion

    #region RWKV7Block Recurrent State

    [Fact(Timeout = 120000)]
    public async Task Block_RecurrentState_InitiallyNull()
    {
        var block = new RWKV7Block<float>(4, 16, 2);
        Assert.Null(block.GetRecurrentState());
        Assert.Null(block.GetPreviousToken());
    }

    [Fact(Timeout = 120000)]
    public async Task Block_RecurrentState_PopulatedAfterForward()
    {
        var block = new RWKV7Block<float>(4, 16, 2);
        // Recurrent streaming state is an inference-mode concept (it is read back only when !IsTrainingMode);
        // training forwards intentionally do not carry state per-sequence.
        block.SetTrainingMode(false);
        var input = CreateRandomTensor(new[] { 1, 4, 16 });
        block.Forward(input);

        Assert.NotNull(block.GetRecurrentState());
        Assert.NotNull(block.GetPreviousToken());
    }

    [Fact(Timeout = 120000)]
    public async Task Block_ResetState_ClearsRecurrentState()
    {
        var block = new RWKV7Block<float>(4, 16, 2);
        block.SetTrainingMode(false);
        var input = CreateRandomTensor(new[] { 1, 4, 16 });
        block.Forward(input);
        Assert.NotNull(block.GetRecurrentState()); // populated by the inference forward...

        block.ResetState();
        Assert.Null(block.GetRecurrentState());    // ...and cleared by ResetState.
        Assert.Null(block.GetPreviousToken());
    }

    #endregion

    #region RWKV7LanguageModel Constructor Tests

    [Fact(Timeout = 120000)]
    public async Task Model_Constructor_ValidParameters_CreatesModel()
    {
        var model = new RWKV7LanguageModel<float>(CreateArch(), new RWKV7Options { VocabSize = 100, ModelDimension = 32, NumLayers = 2, NumHeads = 4 });

        Assert.Equal(100, model.VocabSize);
        Assert.Equal(32, model.ModelDimension);
        Assert.Equal(2, model.NumLayers);
        Assert.Equal(4, model.NumHeads);
        Assert.Equal(3.5, model.FFNMultiplier);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void Model_Constructor_ThrowsWhenVocabSizeNotPositive(int value)
    {
        var options = ValidConstructorOptions();
        options.VocabSize = value;
        AssertConstructorRejects(options, nameof(RWKV7Options.VocabSize));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void Model_Constructor_ThrowsWhenModelDimensionNotPositive(int value)
    {
        var options = ValidConstructorOptions();
        options.ModelDimension = value;
        AssertConstructorRejects(options, nameof(RWKV7Options.ModelDimension));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void Model_Constructor_ThrowsWhenNumLayersNotPositive(int value)
    {
        var options = ValidConstructorOptions();
        options.NumLayers = value;
        AssertConstructorRejects(options, nameof(RWKV7Options.NumLayers));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void Model_Constructor_ThrowsWhenNumHeadsNotPositive(int value)
    {
        var options = ValidConstructorOptions();
        options.NumHeads = value;
        AssertConstructorRejects(options, nameof(RWKV7Options.NumHeads));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void Model_Constructor_ThrowsWhenMaxSequenceLengthNotPositive(int value)
    {
        var options = ValidConstructorOptions();
        options.MaxSequenceLength = value;
        AssertConstructorRejects(options, nameof(RWKV7Options.MaxSequenceLength));
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(-1.0)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void Model_Constructor_ThrowsWhenFfnMultiplierInvalid(double value)
    {
        var options = ValidConstructorOptions();
        options.FfnMultiplier = value;
        AssertConstructorRejects(options, nameof(RWKV7Options.FfnMultiplier));
    }

    [Fact]
    public void Model_Constructor_ThrowsWhenDimensionNotDivisibleByHeads()
    {
        var options = ValidConstructorOptions();
        options.ModelDimension = 33;
        options.NumHeads = 4;
        var exception = Assert.Throws<ArgumentException>(() =>
            new RWKV7LanguageModel<float>(CreateArch(), options));
        Assert.Equal("options", exception.ParamName);
        Assert.Contains("Model dimension (33)", exception.Message, StringComparison.Ordinal);
        Assert.Contains("number of heads (4)", exception.Message, StringComparison.Ordinal);
    }

    private static RWKV7Options ValidConstructorOptions()
    {
        var options = new RWKV7Options
        {
            VocabSize = 100,
            ModelDimension = 16,
            NumLayers = 1,
            NumHeads = 2,
            MaxSequenceLength = 4,
            FfnMultiplier = 3.5,
            Seed = 42
        };
        options.Validate();
        return options;
    }

    private static void AssertConstructorRejects(RWKV7Options options, string expectedProperty)
    {
        var exception = Assert.Throws<ArgumentException>(() =>
            new RWKV7LanguageModel<float>(CreateArch(), options));
        Assert.Equal("options", exception.ParamName);
        Assert.Contains($"{nameof(RWKV7Options)}.{expectedProperty}", exception.Message, StringComparison.Ordinal);
    }

    [Fact(Timeout = 120000)]
    public async Task Model_SupportsTraining_ReturnsTrue()
    {
        var model = new RWKV7LanguageModel<float>(CreateArch(30), new RWKV7Options { VocabSize = 30, ModelDimension = 16, NumLayers = 2, NumHeads = 2 });
        Assert.True(model.SupportsTraining);
    }

    #endregion

    #region RWKV7LanguageModel Predict Tests

    [Fact(Timeout = 120000)]
    public async Task Model_Predict_3D_ProducesCorrectOutputShape()
    {
        int batchSize = 2;
        int seqLen = 4;
        int vocabSize = 50;
        int modelDim = 32;

        var model = new RWKV7LanguageModel<float>(CreateArch(vocabSize), new RWKV7Options { VocabSize = vocabSize, ModelDimension = modelDim, NumLayers = 2, NumHeads = 4, MaxSequenceLength = seqLen });

        var input = CreateTokenInput(batchSize, seqLen, vocabSize);
        var output = model.Predict(input);

        Assert.Equal(new[] { batchSize, seqLen, vocabSize }, output.Shape.ToArray());
        Assert.False(ContainsNaN(output));
    }

    [Fact(Timeout = 120000)]
    public async Task Model_Predict_2D_ProducesCorrectOutputShape()
    {
        int seqLen = 4;
        int vocabSize = 50;
        int modelDim = 32;

        var model = new RWKV7LanguageModel<float>(CreateArch(vocabSize), new RWKV7Options { VocabSize = vocabSize, ModelDimension = modelDim, NumLayers = 2, NumHeads = 4, MaxSequenceLength = seqLen });

        // One unbatched sequence of ids. [1, seq] in, [1, seq, vocab] logits out.
        var input = CreateTokenInput(1, seqLen, vocabSize);
        var output = model.Predict(input);

        Assert.Equal(new[] { 1, seqLen, vocabSize }, output.Shape.ToArray());
        Assert.False(ContainsNaN(output));
    }

    [Fact(Timeout = 120000)]
    public async Task Model_Predict_ProducesNonTrivialOutput()
    {
        int seqLen = 4;
        int vocabSize = 20;

        var model = new RWKV7LanguageModel<float>(CreateArch(vocabSize), new RWKV7Options { VocabSize = vocabSize, ModelDimension = 16, NumLayers = 2, NumHeads = 2, MaxSequenceLength = seqLen });

        var input = CreateTokenInput(1, seqLen, vocabSize);
        var output = model.Predict(input);

        var arr = output.ToArray();
        bool hasVariation = false;
        for (int i = 1; i < arr.Length; i++)
        {
            if (MathF.Abs(arr[i] - arr[0]) > 1e-6f)
            {
                hasVariation = true;
                break;
            }
        }
        Assert.True(hasVariation, "Output should have variation across positions and vocab");
    }

    [Fact(Timeout = 120000)]
    public async Task Model_Predict_AfterBatchSizeChange_StartsFromZeroShift()
    {
        // Issue #3003: in inference mode RWKV7Block carries the last token (and WKV state) of the previous call. A
        // [1, 8] call followed by a [2, 8] call used to reshape the carried [1, D] token to [2, 1, D] and throw. The
        // carried state belongs to another batch, so the [2, 8] call must equal a fresh model's [2, 8] call.
        await Task.Yield();
        var options = new RWKV7Options { Seed = 42, VocabSize = 32, ModelDimension = 16, NumLayers = 2, NumHeads = 2, MaxSequenceLength = 8 };
        var model = new RWKV7LanguageModel<double>(CreateDoubleArch(32), options);
        // Move every parameter off its initial value: the reference init zeroes the projections that write into the
        // residual stream, which would make the carried state invisible in the output.
        var initial = model.GetParameters();
        var p = new double[initial.Length];
        for (int i = 0; i < p.Length; i++) p[i] = initial[i] + 0.05 * Math.Sin(1.37 * i + 0.1);
        model.SetParameters(new Vector<double>(p));
        model.SetTrainingMode(false);

        var single = new Tensor<double>(new[] { 1, 8 });
        var pair = new Tensor<double>(new[] { 2, 8 });
        for (int t = 0; t < 8; t++)
        {
            single[new[] { 0, t }] = (t * 7 + 3) % 32;
            pair[new[] { 0, t }] = (t * 5 + 1) % 32;
            pair[new[] { 1, t }] = (t * 11 + 2) % 32;
        }

        model.Predict(single);
        var afterBatchChange = model.Predict(pair);

        var fresh = new RWKV7LanguageModel<double>(CreateDoubleArch(32), options);
        fresh.SetParameters(new Vector<double>(p));
        fresh.SetTrainingMode(false);
        var expected = fresh.Predict(pair);

        Assert.Equal(new[] { 2, 8, 32 }, afterBatchChange.Shape.ToArray());
        var got = afterBatchChange.ToArray();
        var want = expected.ToArray();
        for (int i = 0; i < got.Length; i++)
            Assert.True(Math.Abs(got[i] - want[i]) <= 1e-12 * (1 + Math.Abs(want[i])), $"logit[{i}]: {got[i]:R} vs fresh {want[i]:R}");
    }

    /// <summary>
    /// Every call is a text of its own. The blocks keep their last state for the next call, and with a batch of the same size
    /// the answer for a text depended on the text asked before it: alone, after another one and in a table differed.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task Model_Predict_DoesNotDependOnTheTextBefore()
    {
        await Task.Yield();
        var model = new RWKV7LanguageModel<double>(CreateDoubleArch(32), new RWKV7Options
        {
            Seed = 42, VocabSize = 32, ModelDimension = 16, NumLayers = 2, NumHeads = 2, MaxSequenceLength = 8,
        });
        // Off the reference init, whose zero projections hide the state (see the test above).
        var p = model.GetParameters().ToArray();
        for (int i = 0; i < p.Length; i++) p[i] += 0.05 * Math.Sin(1.37 * i + 0.1);
        model.SetParameters(new Vector<double>(p));
        model.SetTrainingMode(false);

        var first = new Tensor<double>(new[] { 1, 8 });
        var second = new Tensor<double>(new[] { 1, 8 });
        var both = new Tensor<double>(new[] { 2, 8 });
        for (int t = 0; t < 8; t++)
        {
            both[new[] { 0, t }] = first[new[] { 0, t }] = (t * 7 + 3) % 32;
            both[new[] { 1, t }] = second[new[] { 0, t }] = (t * 5 + 1) % 32;
        }

        var alone = model.Predict(first).ToArray();
        var other = model.Predict(second).ToArray();
        var again = model.Predict(first).ToArray();
        var table = model.Predict(both).ToArray();
        for (int i = 0; i < alone.Length; i++)
        {
            Assert.Equal(alone[i], again[i], 10);
            Assert.Equal(alone[i], table[i], 10);
            Assert.Equal(other[i], table[alone.Length + i], 10);
        }
    }

    /// <summary>A stack told to carry its state gives a text in two parts the answers of the whole text.</summary>
    [Fact(Timeout = 120000)]
    public async Task Stack_ContinuesATextOnlyWhenAsked()
    {
        await Task.Yield();
        var stack = new Rwkv7Stack<double>(2, 8, modelDimension: 8, numHeads: 2);
        var values = Enumerable.Range(0, 64).Select(i => Math.Sin(0.9 * i + 0.3)).ToArray();
        Tensor<double> Part(int from, int steps) =>
            new(new[] { 1, steps, 8 }, new Vector<double>(values.Skip(from * 8).Take(steps * 8).ToArray()));
        stack.SetTrainingMode(false);
        _ = stack.Forward(Part(0, 8));
        var p = stack.GetParameters().ToArray();
        for (int i = 0; i < p.Length; i++) p[i] += 0.05 * Math.Sin(1.37 * i + 0.1);
        stack.SetParameters(new Vector<double>(p));

        var whole = stack.Forward(Part(0, 8)).ToArray();
        Assert.Equal(whole, stack.Forward(Part(0, 8)).ToArray());

        ((IStreamingStateLayer)stack).CarriesState = true;
        _ = stack.Forward(Part(0, 4));
        var rest = stack.Forward(Part(4, 4)).ToArray();
        for (int i = 0; i < rest.Length; i++) Assert.Equal(whole[32 + i], rest[i], 10);
    }

    #endregion

    #region RWKV7LanguageModel Backward Tests



    [Fact(Timeout = 120000)]
    public async Task Model_Train_ForwardBackwardUpdate_NoErrors()
    {
        int seqLen = 4;
        int vocabSize = 20;

        var model = new RWKV7LanguageModel<float>(CreateArch(vocabSize), new RWKV7Options { VocabSize = vocabSize, ModelDimension = 16, NumLayers = 2, NumHeads = 2, MaxSequenceLength = seqLen });

        var input = CreateTokenInput(1, seqLen, vocabSize);
        var expected = CreateOneHotTarget(1, seqLen, vocabSize, seed: 99);

        model.Train(input, expected);

        model.ResetState();
        var output2 = model.Predict(input);
        Assert.Equal(new[] { 1, seqLen, vocabSize }, output2.Shape.ToArray());
        Assert.False(ContainsNaN(output2));
    }

    #endregion

    #region RWKV7LanguageModel Parameter Management

    [Fact(Timeout = 120000)]
    public async Task Model_GetParameters_SetParameters_RoundTrip()
    {
        var model = new RWKV7LanguageModel<float>(CreateArch(30), new RWKV7Options { VocabSize = 30, ModelDimension = 16, NumLayers = 2, NumHeads = 2, MaxSequenceLength = 4 });

        var params1 = model.GetParameters();
        Assert.True(params1.Length > 0);
        Assert.Equal(model.ParameterCount, params1.Length);

        model.SetParameters(params1);
        var params2 = model.GetParameters();

        Assert.Equal(params1.Length, params2.Length);
        for (int i = 0; i < params1.Length; i++)
            Assert.Equal(params1[i], params2[i]);
    }

    [Fact(Timeout = 120000)]
    public async Task Model_SetParameters_ThrowsOnWrongLength()
    {
        var model = new RWKV7LanguageModel<float>(CreateArch(30), new RWKV7Options { VocabSize = 30, ModelDimension = 16, NumLayers = 2, NumHeads = 2, MaxSequenceLength = 4 });
        Assert.Throws<ArgumentException>(() => model.SetParameters(new Vector<float>(10)));
    }

    [Fact(Timeout = 120000)]
    public async Task Model_Predict_DeterministicWithSameParameters()
    {
        int seqLen = 4;
        int vocabSize = 20;

        var model1 = new RWKV7LanguageModel<float>(CreateArch(vocabSize), new RWKV7Options { VocabSize = vocabSize, ModelDimension = 16, NumLayers = 2, NumHeads = 2, MaxSequenceLength = seqLen });
        var model2 = new RWKV7LanguageModel<float>(CreateArch(vocabSize), new RWKV7Options { VocabSize = vocabSize, ModelDimension = 16, NumLayers = 2, NumHeads = 2, MaxSequenceLength = seqLen });

        model2.SetParameters(model1.GetParameters());

        var input = CreateTokenInput(1, seqLen, vocabSize);
        var output1 = model1.Predict(input);
        var output2 = model2.Predict(input);

        var arr1 = output1.ToArray();
        var arr2 = output2.ToArray();
        for (int i = 0; i < arr1.Length; i++)
        {
            Assert.True(MathF.Abs(arr1[i] - arr2[i]) < 1e-5f,
                $"Mismatch at {i}: {arr1[i]:G6} vs {arr2[i]:G6}");
        }
    }

    #endregion

    #region RWKV7LanguageModel State

    [Fact(Timeout = 120000)]
    public async Task Model_ResetState_AllowsReuse()
    {
        var model = new RWKV7LanguageModel<float>(CreateArch(20), new RWKV7Options { VocabSize = 20, ModelDimension = 16, NumLayers = 2, NumHeads = 2, MaxSequenceLength = 4 });
        var input = CreateTokenInput(1, 4, 20);

        model.Predict(input);
        model.ResetState();

        var output = model.Predict(input);
        Assert.NotNull(output);
        Assert.False(ContainsNaN(output));
    }

    #endregion

    #region RWKV7LanguageModel Metadata

    [Fact(Timeout = 120000)]
    public async Task Model_GetModelMetadata_ContainsExpectedKeys()
    {
        var model = new RWKV7LanguageModel<float>(CreateArch(100), new RWKV7Options { VocabSize = 100, ModelDimension = 64, NumLayers = 4, NumHeads = 8, MaxSequenceLength = 32 });
        var metadata = model.GetModelMetadata();


        Assert.True(metadata.AdditionalInfo.ContainsKey("VocabSize"));
        Assert.True(metadata.AdditionalInfo.ContainsKey("ModelDimension"));
        Assert.True(metadata.AdditionalInfo.ContainsKey("NumLayers"));
        Assert.True(metadata.AdditionalInfo.ContainsKey("NumHeads"));
        Assert.True(metadata.AdditionalInfo.ContainsKey("Architecture"));
        Assert.Equal(100, metadata.AdditionalInfo["VocabSize"]);
        Assert.Equal(64, metadata.AdditionalInfo["ModelDimension"]);
        Assert.Equal(4, metadata.AdditionalInfo["NumLayers"]);
        Assert.Equal(8, metadata.AdditionalInfo["NumHeads"]);
        Assert.Equal("RWKV-7-Goose", metadata.AdditionalInfo["Architecture"]);
    }

    #endregion

    #region RWKV7LanguageModel Double Precision

    [Fact(Timeout = 120000)]
    public async Task Model_Predict_Double_ProducesValidOutput()
    {
        int seqLen = 4;
        int vocabSize = 20;

        var model = new RWKV7LanguageModel<double>(CreateDoubleArch(vocabSize), new RWKV7Options { VocabSize = vocabSize, ModelDimension = 16, NumLayers = 2, NumHeads = 2, MaxSequenceLength = seqLen });

        var input = CreateTokenDoubleInput(1, seqLen, vocabSize);
        var output = model.Predict(input);

        Assert.Equal(new[] { 1, seqLen, vocabSize }, output.Shape.ToArray());
        Assert.False(ContainsNaNDouble(output));
    }

    #endregion

    #region RWKV7LanguageModel Multi-Layer

    [Fact(Timeout = 120000)]
    public async Task Model_MultiLayer_ProducesNonTrivialOutput()
    {
        int seqLen = 4;
        int vocabSize = 20;

        var model = new RWKV7LanguageModel<float>(CreateArch(vocabSize), new RWKV7Options { VocabSize = vocabSize, ModelDimension = 16, NumLayers = 4, NumHeads = 2, MaxSequenceLength = seqLen });

        var input = CreateTokenInput(1, seqLen, vocabSize);
        var output = model.Predict(input);

        var arr = output.ToArray();
        bool hasVariation = false;
        for (int i = 1; i < arr.Length; i++)
        {
            if (MathF.Abs(arr[i] - arr[0]) > 1e-6f)
            {
                hasVariation = true;
                break;
            }
        }
        Assert.True(hasVariation, "Multi-layer output should have variation");
    }

    #endregion

    #region RWKV7LanguageModelOptions

    [Fact(Timeout = 120000)]
    public async Task Options_DefaultValues_AreCorrect()
    {
        var options = new AiDotNet.Models.Options.RWKV7LanguageModelOptions<float>();

        Assert.Equal(65536, options.VocabSize);
        Assert.Equal(768, options.ModelDimension);
        Assert.Equal(12, options.NumLayers);
        Assert.Equal(12, options.NumHeads);
        Assert.Equal(3.5, options.FFNMultiplier);
        Assert.Equal(4096, options.MaxSequenceLength);
        Assert.Equal(0.0, options.DropoutRate);
        Assert.Null(options.Seed);
    }

    [Fact(Timeout = 120000)]
    public async Task Options_CopyConstructor_CopiesAllValues()
    {
        var original = new AiDotNet.Models.Options.RWKV7LanguageModelOptions<float>
        {
            VocabSize = 32000,
            ModelDimension = 2048,
            NumLayers = 24,
            NumHeads = 32,
            FFNMultiplier = 4.0,
            MaxSequenceLength = 8192,
            DropoutRate = 0.05,
            Seed = 42
        };

        var copy = new AiDotNet.Models.Options.RWKV7LanguageModelOptions<float>(original);

        Assert.Equal(original.VocabSize, copy.VocabSize);
        Assert.Equal(original.ModelDimension, copy.ModelDimension);
        Assert.Equal(original.NumLayers, copy.NumLayers);
        Assert.Equal(original.NumHeads, copy.NumHeads);
        Assert.Equal(original.FFNMultiplier, copy.FFNMultiplier);
        Assert.Equal(original.MaxSequenceLength, copy.MaxSequenceLength);
        Assert.Equal(original.DropoutRate, copy.DropoutRate);
        Assert.Equal(original.Seed, copy.Seed);
    }

    [Fact(Timeout = 120000)]
    public async Task Options_CopyConstructor_ThrowsOnNull()
    {
        Assert.Throws<ArgumentNullException>(() =>
            new AiDotNet.Models.Options.RWKV7LanguageModelOptions<float>(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Models.Options.RWKV7LanguageModelOptions<float>>()));
    }

    [Fact(Timeout = 120000)]
    public async Task Options_CanConstructModelFromOptions()
    {
        var options = new AiDotNet.Models.Options.RWKV7LanguageModelOptions<float>
        {
            VocabSize = 30,
            ModelDimension = 16,
            NumLayers = 2,
            NumHeads = 2,
            FFNMultiplier = 3.5,
            MaxSequenceLength = 8
        };

        var model = new RWKV7LanguageModel<float>(CreateArch(options.VocabSize), new RWKV7Options { VocabSize = options.VocabSize, ModelDimension = options.ModelDimension, NumLayers = options.NumLayers, NumHeads = options.NumHeads, FfnMultiplier = options.FFNMultiplier, MaxSequenceLength = options.MaxSequenceLength });

        Assert.Equal(options.VocabSize, model.VocabSize);
        Assert.Equal(options.ModelDimension, model.ModelDimension);
        Assert.Equal(options.NumLayers, model.NumLayers);
        Assert.Equal(options.NumHeads, model.NumHeads);
    }

    #endregion

    #region Helpers

    /// <summary>A [batch, seq] tensor of TOKEN IDS — what this model consumes.</summary>
    /// <remarks>
    /// RWKV7LanguageModel begins with an EmbeddingLayer(vocab, modelDim) id lookup, so a one-hot
    /// [batch, seq, vocab] tensor was read as a length-vocab sequence and the model returned logits
    /// with one extra trailing axis ([2, 4, 50] came back as [2, 4, 50, 50]).
    /// </remarks>
    private static Tensor<float> CreateTokenInput(int batchSize, int seqLen, int vocabSize, int seed = 42)
    {
        var tensor = new Tensor<float>(new[] { batchSize, seqLen });
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);

        for (int b = 0; b < batchSize; b++)
            for (int t = 0; t < seqLen; t++)
                tensor[new[] { b, t }] = random.Next(vocabSize);

        return tensor;
    }

    /// <summary>A one-hot [batch, seq, vocab] tensor, the shape of a training TARGET.</summary>
    private static Tensor<float> CreateOneHotTarget(int batchSize, int seqLen, int vocabSize, int seed = 42)
    {
        var tensor = new Tensor<float>(new[] { batchSize, seqLen, vocabSize });
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);

        for (int b = 0; b < batchSize; b++)
            for (int t = 0; t < seqLen; t++)
                tensor[new[] { b, t, random.Next(vocabSize) }] = 1.0f;

        return tensor;
    }

    /// <summary>The double-typed counterpart of <see cref="CreateTokenInput"/>.</summary>
    private static Tensor<double> CreateTokenDoubleInput(int batchSize, int seqLen, int vocabSize, int seed = 42)
    {
        var tensor = new Tensor<double>(new[] { batchSize, seqLen });
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);

        for (int b = 0; b < batchSize; b++)
            for (int t = 0; t < seqLen; t++)
                tensor[new[] { b, t }] = random.Next(vocabSize);

        return tensor;
    }

    private static Tensor<float> CreateRandomTensor(int[] shape, int seed = 42)
    {
        var tensor = new Tensor<float>(shape);
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        for (int i = 0; i < tensor.Length; i++)
            tensor[i] = (float)(random.NextDouble() * 2 - 1);
        return tensor;
    }

    private static bool ContainsNaN(Tensor<float> tensor)
    {
        foreach (var value in tensor.ToArray())
            if (float.IsNaN(value)) return true;
        return false;
    }

    private static bool ContainsNaNDouble(Tensor<double> tensor)
    {
        foreach (var value in tensor.ToArray())
            if (double.IsNaN(value)) return true;
        return false;
    }

    #endregion
}
