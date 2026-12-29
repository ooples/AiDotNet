using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Regression tests verifying paper-faithful decay/time-step initialization in <see cref="Mamba2Block{T}"/>
/// and <see cref="GatedLinearAttentionLayer{T}"/> and end-to-end learning through <see cref="AiModelBuilder{T,TInput,TOutput}"/>
/// for <see cref="Mamba2LanguageModel{T}"/>, <see cref="Zamba2LanguageModel{T}"/>, and <see cref="GLALanguageModel{T}"/>.
/// </summary>
public class LanguageModelDecayInitTests
{
    private static (Tensor<float> Inputs, Tensor<float> Targets) BuildLongRangeClassificationData(
        int samples, int seqLen, int vocabSize)
    {
        var x = new float[samples * seqLen];
        var y = new float[samples * seqLen];

        int classBase = vocabSize - 2;
        for (int s = 0; s < samples; s++)
        {
            int label = s % 2;
            // Place the class-bearing cue token near the START of the sequence (position 1) followed by
            // a shared filler span (positions 2..seqLen-2) and a fixed readout token (position seqLen-1)
            // so the model must retain position 1 across the full sequence to classify at the final step.
            int row = s * seqLen;
            x[row] = 2f;
            x[row + 1] = label == 0 ? 3f : 4f;
            for (int t = 2; t < seqLen - 1; t++)
            {
                x[row + t] = 5 + ((t + (s % 3)) % 4);
            }
            x[row + seqLen - 1] = 2f;
            for (int t = 0; t < seqLen - 1; t++)
            {
                y[row + t] = x[row + t + 1];
            }
            y[row + seqLen - 1] = classBase + label;
        }

        return (
            new Tensor<float>(new[] { samples, seqLen }, new Vector<float>(x)),
            new Tensor<float>(new[] { samples, seqLen }, new Vector<float>(y)));
    }

    private static double EvaluateLastTokenAccuracy(
        NeuralNetworkBase<float> model, Tensor<float> inputs, Tensor<float> targets, int vocabSize)
    {
        int samples = inputs.Shape[0];
        int seqLen = inputs.Shape[1];
        int correct = 0;

        var logits = model.Predict(inputs);
        for (int s = 0; s < samples; s++)
        {
            int targetToken = (int)targets[(s * seqLen) + seqLen - 1];
            int offset = ((s * seqLen) + seqLen - 1) * vocabSize;
            int predicted = 0;
            for (int token = 1; token < vocabSize; token++)
            {
                if (logits[offset + token] > logits[offset + predicted])
                    predicted = token;
            }
            if (predicted == targetToken) correct++;
        }

        return (double)correct / samples;
    }

    [Fact]
    public void Mamba2Block_PropagatesEarlyTokenSignalToFinalPositionAtInit()
    {
        // With inverse-softplus log-uniform dt in [0.001, 0.1], early-token perturbations must reach the
        // final position over a 24-token sequence instead of decaying to ~0 within 2 steps.
        const int seqLen = 24;
        const int modelDim = 32;
        var block = new Mamba2Block<double>(seqLen, modelDim, stateDimension: 8, numHeads: 4, expandFactor: 2, convKernelSize: 4, chunkSize: 8);

        var a = new Tensor<double>(new[] { 1, seqLen, modelDim });
        var b = new Tensor<double>(new[] { 1, seqLen, modelDim });
        for (int d = 0; d < modelDim; d++)
        {
            a[0, 0, d] = d % 2 == 0 ? 1.0 : 0.2;
            b[0, 0, d] = d % 2 == 0 ? 0.2 : 1.0;
            // Non-zero readout token at the final step so C_{T-1} is non-zero and reads the carried state.
            a[0, seqLen - 1, d] = 0.5;
            b[0, seqLen - 1, d] = 0.5;
        }

        var outA = block.Forward(a);
        var outB = block.Forward(b);
        double maxDiff = 0.0;
        for (int d = 0; d < modelDim; d++)
        {
            maxDiff = Math.Max(maxDiff, Math.Abs(outA[0, seqLen - 1, d] - outB[0, seqLen - 1, d]));
        }

        Assert.True(maxDiff > 1e-6, $"Expected Mamba2Block to carry signal from t=0 to t={seqLen - 1}; maxDiff={maxDiff:E3}");
    }

    [Fact]
    public void GatedLinearAttentionLayer_PropagatesEarlyTokenSignalToFinalPositionAtInit()
    {
        // With _gateBias = 2.0 (sigmoid(2) ~= 0.88), early-token perturbations must reach the final position
        // over a 24-token sequence instead of decaying by 0.5^24 ~= 6e-8.
        const int seqLen = 24;
        const int modelDim = 32;
        var layer = new GatedLinearAttentionLayer<double>(seqLen, modelDim, numHeads: 4);

        var a = new Tensor<double>(new[] { 1, seqLen, modelDim });
        var b = new Tensor<double>(new[] { 1, seqLen, modelDim });
        for (int d = 0; d < modelDim; d++)
        {
            // Distinct (non-sign-flipped) early tokens because k_0 * v_0^T is even under x_0 -> -x_0.
            a[0, 0, d] = d % 2 == 0 ? 1.0 : 0.2;
            b[0, 0, d] = d % 2 == 0 ? 0.2 : 1.0;
            a[0, seqLen - 1, d] = 0.5;
            b[0, seqLen - 1, d] = 0.5;
        }

        var outA = layer.Forward(a);
        var outB = layer.Forward(b);
        double maxDiff = 0.0;
        for (int d = 0; d < modelDim; d++)
        {
            maxDiff = Math.Max(maxDiff, Math.Abs(outA[0, seqLen - 1, d] - outB[0, seqLen - 1, d]));
        }

        Assert.True(maxDiff > 1e-3, $"Expected GatedLinearAttentionLayer to carry signal from t=0 to t={seqLen - 1}; maxDiff={maxDiff:E3}");
    }

    [Theory(Timeout = 180000)]
    [InlineData("Mamba2")]
    [InlineData("Zamba2")]
    [InlineData("GLA")]
    public async Task LanguageModel_LearnsLongRangeClassificationThroughAiModelBuilder_AndRoundTrips(string modelKind)
    {
        await Task.Yield();
        const int vocabSize = 24;
        const int seqLen = 10;
        const int samples = 32;
        const int modelDim = 32;
        const int numLayers = 2;
        const int numHeads = 4;
        const int seed = 101;

        var arch = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.TextGeneration,
            inputSize: vocabSize,
            outputSize: vocabSize)
        {
            RandomSeed = seed,
        };

        NeuralNetworkBase<float> CreateModel() => modelKind switch
        {
            "Mamba2" => new Mamba2LanguageModel<float>(arch, new Mamba2Options
            {
                VocabSize = vocabSize,
                ModelDimension = modelDim,
                NumLayers = numLayers,
                StateDimension = 8,
                NumHeads = numHeads,
                MaxSequenceLength = seqLen,
                Seed = seed,
            }),
            "Zamba2" => new Zamba2LanguageModel<float>(arch, new Zamba2Options
            {
                VocabSize = vocabSize,
                ModelDimension = modelDim,
                NumLayers = numLayers,
                StateDimension = 8,
                NumHeads = numHeads,
                AttentionInterval = 2,
                MaxSequenceLength = seqLen,
                Seed = seed,
            }),
            "GLA" => new GLALanguageModel<float>(arch, new GLAOptions
            {
                VocabSize = vocabSize,
                ModelDimension = modelDim,
                NumLayers = numLayers,
                NumHeads = numHeads,
                MaxSequenceLength = seqLen,
                Seed = seed,
            }),
            _ => throw new ArgumentOutOfRangeException(nameof(modelKind)),
        };

        var model = CreateModel();
        var (x, y) = BuildLongRangeClassificationData(samples, seqLen, vocabSize);
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(model,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxIterations = 80,
                BatchSize = 8,
                UseEarlyStopping = false,
                InitialLearningRate = 1e-2,
                Seed = seed,
            });

        var before = model.GetParameters().ToArray();
        var beforeLayer1 = model.Layers[1].GetParameters().ToArray();
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();

        var after = model.GetParameters().ToArray();
        var afterLayer1 = model.Layers[1].GetParameters().ToArray();
        float maxLayer1Diff = Enumerable.Range(0, beforeLayer1.Length).Max(i => Math.Abs(beforeLayer1[i] - afterLayer1[i]));
        Assert.Contains(Enumerable.Range(0, before.Length), i => before[i] != after[i]);

        double accuracy = EvaluateLastTokenAccuracy(model, x, y, vocabSize);
        Assert.True(accuracy >= 0.75, $"{modelKind}: expected long-range accuracy >= 75%, got {accuracy:P1} (lastLoss={model.GetLastLoss():G4}, maxLayer1Diff={maxLayer1Diff:E3})");

        // Bit-exact save/reload
        var predBefore = model.Predict(x);
        var bytes = model.Serialize();
        var reloaded = CreateModel();
        reloaded.Deserialize(bytes);
        var predAfter = reloaded.Predict(x);
        Assert.Equal(predBefore.Shape.ToArray(), predAfter.Shape.ToArray());
        for (int i = 0; i < predBefore.Length; i++)
            Assert.Equal(BitConverter.GetBytes(predBefore[i]), BitConverter.GetBytes(predAfter[i]));

        Assert.NotNull(result);
    }

    [Fact]
    public void GatedLinearAttentionLayer_CheckpointCompatibility_RoundTripsScaledAndRejectsLegacyUnscaled()
    {
        const int seqLen = 6;
        const int modelDim = 16;
        const int numHeads = 4; // headDim = 4 -> 1 / sqrt(headDim) = 0.5

        var layer = new GatedLinearAttentionLayer<double>(seqLen, modelDim, numHeads);
        var input = new Tensor<double>(new[] { 1, seqLen, modelDim });
        for (int t = 0; t < seqLen; t++)
        {
            for (int d = 0; d < modelDim; d++)
            {
                input[0, t, d] = 0.1 * ((t + 1) * (d % 5 + 1));
            }
        }

        // 1. Current scaled-query checkpoint round-trips identically.
        var scaledOut = layer.Forward(input);
        byte[] v2Bytes;
        using (var ms = new MemoryStream())
        using (var writer = new BinaryWriter(ms))
        {
            layer.Serialize(writer);
            writer.Flush();
            v2Bytes = ms.ToArray();
        }

        var reloadedV2 = new GatedLinearAttentionLayer<double>(seqLen, modelDim, numHeads);
        using (var ms = new MemoryStream(v2Bytes))
        using (var reader = new BinaryReader(ms))
        {
            reloadedV2.Deserialize(reader);
        }

        var reloadedV2Out = reloadedV2.Forward(input);
        Assert.Equal(scaledOut.Shape.ToArray(), reloadedV2Out.Shape.ToArray());
        for (int i = 0; i < scaledOut.Length; i++)
            Assert.Equal(scaledOut[i], reloadedV2Out[i], 12);

        // 2. Legacy checkpoint (ParameterLayoutNode.Buffers has count = 0, no _queryScaleMarker) is rejected with a clear InvalidDataException.
        byte[] layoutBufferEntry;
        using (var entryMs = new MemoryStream())
        using (var entryWriter = new BinaryWriter(entryMs))
        {
            entryWriter.Write(1); // layout.Buffers.Length = 1
            entryWriter.Write("_queryScaleMarker");
            entryWriter.Write(1); // rank = 1
            entryWriter.Write(1); // shape[0] = 1
            entryWriter.Flush();
            layoutBufferEntry = entryMs.ToArray();
        }

        int layoutEntryOffset = -1;
        for (int i = 0; i <= v2Bytes.Length - layoutBufferEntry.Length; i++)
        {
            bool match = true;
            for (int j = 0; j < layoutBufferEntry.Length; j++)
            {
                if (v2Bytes[i + j] != layoutBufferEntry[j]) { match = false; break; }
            }
            if (match) { layoutEntryOffset = i; break; }
        }
        Assert.True(layoutEntryOffset >= 0, "Expected _queryScaleMarker in serialized ParameterLayoutNode.Buffers.");

        byte[] legacyBytes;
        using (var legacyMs = new MemoryStream())
        {
            legacyMs.Write(v2Bytes, 0, layoutEntryOffset);
            legacyMs.Write(BitConverter.GetBytes(0), 0, sizeof(int)); // layout.Buffers.Length = 0
            int tailOffset = layoutEntryOffset + layoutBufferEntry.Length;
            legacyMs.Write(v2Bytes, tailOffset, v2Bytes.Length - tailOffset);
            legacyBytes = legacyMs.ToArray();
        }

        var reloadedLegacy = new GatedLinearAttentionLayer<double>(seqLen, modelDim, numHeads);
        using var rms = new MemoryStream(legacyBytes);
        using var rbr = new BinaryReader(rms);
        var ex = Assert.Throws<InvalidDataException>(() => reloadedLegacy.Deserialize(rbr));
        Assert.Contains("query scaling", ex.Message, StringComparison.OrdinalIgnoreCase);
    }
}
