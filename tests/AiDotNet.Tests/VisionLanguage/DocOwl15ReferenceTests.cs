using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.VisionLanguage.Document;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

public sealed class DocOwl15ReferenceTests
{
    [Fact]
    public void HorizontalReducerAndModalityRouting_MatchTorchThroughCacheAndTraining()
    {
        using var reference = new VisualChatReference("docowl15_reference.json");
        var engine = AiDotNetEngine.Current;
        var layers = new List<LayerBase<double>>();
        var network = new DocOwl15Network<double>(engine, layers,
            new ClipVisionConfiguration
            {
                ImageSize = 56, PatchSize = 14, Hidden = 4, Layers = 1, Intermediate = 16, Heads = 2, LayerNormEpsilon = 1e-6,
            },
            new LlamaConfiguration
            {
                VocabSize = 32, Hidden = 8, Layers = 2, Intermediate = 16, Heads = 2, KeyValueHeads = 2, RmsEpsilon = 1e-6,
            });
        network.LoadWeights(TorchTensorSource.From(MPLUGDocOwlPaperTests.Parameter));
        var tiles = new Tensor<double>(Enumerable.Range(0, 2 * 3 * 56 * 56)
            .Select(i => i % 257 / 128.0 - 1).ToArray(), new[] { 2, 3, 56, 56 });
        double[] Expected(string key) => VisualChatReference.Values(reference.Fixture, key);
        var visual = network.Encode(tiles);
        Assert.Equal(new[] { 2, 5, 8 }, visual.Shape.ToArray());
        VisualChatReference.Same(Expected("visual"), visual, "two reduced tiles");

        // Different spans per batch row expose mixing tokens across pages and misrouting image EOS.
        Tensor<double> Sequence(Tensor<double> images)
        {
            var text = network.Decoder.Embed(new[,] { { 1, 4, 7, 10 }, { 1, 3, 8, 11 } });
            var batch = new Tensor<double>[2];
            for (int i = 0; i < batch.Length; i++)
            {
                int split = i + 1;
                var row = engine.TensorNarrow(text, 0, i, 1);
                batch[i] = engine.TensorConcatenate(new[]
                {
                    engine.TensorNarrow(row, 1, 0, split), engine.TensorNarrow(images, 0, i, 1),
                    engine.TensorNarrow(row, 1, split, 4 - split),
                }, 1);
            }
            return engine.TensorConcatenate(batch, 0);
        }

        static bool[,] Flags(int length)
        {
            var mask = new bool[2, length];
            for (int page = 0; page < 2; page++)
                for (int i = 0; i < 5; i++) mask[page, page + i + 1] = true;
            return mask;
        }

        var input = Sequence(visual);
        var scores = network.Forward(input, Flags(9));
        VisualChatReference.Same(Expected("logits"), scores, "modality-adaptive attention");
        Assert.Throws<ArgumentException>(() => network.Forward(input, Flags(8)));
        Assert.False(scores.ToArray().SequenceEqual(network.Forward(input, new bool[2, 9]).ToArray()));
        var cache = new LlamaCache<double>();
        var prompt = network.Forward(engine.TensorNarrow(input, 1, 0, 8), Flags(8), cache);
        var completion = network.Forward(engine.TensorNarrow(input, 1, 8, 1), new bool[2, 1], cache, lastLogitsOnly: true);
        VisualChatReference.Same(Expected("logits"), engine.TensorConcatenate(new[] { prompt, completion }, 1), "cached");
        Assert.Equal(9, cache.Length);

        var labels = new[,]
        {
            { -100, -100, -100, -100, -100, -100, -100, 7, 10 },
            { -100, -100, -100, -100, -100, -100, -100, 8, 11 },
        };
        Tensor<double> Forward(Tensor<double> pixels) => network.Forward(Sequence(network.Encode(pixels)), Flags(9));
        var parameters = TapeTrainingStep<double>.CollectParameters(layers, structureVersion: -1);
        void CheckVector(string key, double[] values) => VisualChatReference.Same(Expected(key),
            new Tensor<double>(values, new[] { values.Length }), key);
        var loss = TapeTrainingStep<double>.Step(TapeTrainingStep<double>.CollectTrainableLayers(layers, structureVersion: -1),
            tiles, new Tensor<double>(new[] { 1 }), 0.001, Forward,
            (prediction, _) => network.Decoder.CausalLmLoss(prediction, labels),
            gradients => CheckVector("gradients", parameters.SelectMany(weight => gradients[weight].ToArray()).ToArray()));
        Assert.InRange(Math.Abs(Assert.Single(Expected("loss")) - loss), 0, 1e-10);
        CheckVector("updated", parameters.SelectMany(parameter => parameter.ToArray()).ToArray());
        VisualChatReference.Same(Expected("trained"), Forward(tiles), "post-update logits");
    }
}
