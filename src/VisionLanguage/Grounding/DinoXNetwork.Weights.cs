using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.Grounding;

internal sealed partial class DinoXNetwork<T>
{
    /// <summary>
    /// Loads a state dict: the detector under Hugging Face's Grounding DINO names, CLIP's text side under <c>text_model.</c>
    /// and <c>text_projection.weight</c>, and the parts DINO-X adds under names of this library, since none were published.
    /// </summary>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        Detector.LoadTorchWeights(source);
        _text.LoadTorchWeights(source.WithPrefix("text_model."));
        LoadOwnParts(source);
    }

    private void LoadOwnParts(TorchTensorSource source)
    {
        var c = Configuration;
        int d = Dim, points = c.Detector.DecoderPoints, levels = c.Detector.Levels;
        void Linear(DenseLayer<T> layer, string name, int inputs, int outputs)
            => TorchParameters.Linear(_engine, layer, inputs, outputs, source, $"{name}.weight", $"{name}.bias");
        void Norm(LayerNormalizationLayer<T> norm, string name) => TorchParameters.LayerNorm(_engine, norm, source, $"{name}.weight", $"{name}.bias");
        void Attention(GroundingDinoNetwork<T>.Attention a, string name)
        {
            Linear(a.Query, $"{name}.query", d, d);
            Linear(a.Key, $"{name}.key", d, d);
            Linear(a.Value, $"{name}.value", d, d);
            Linear(a.Output, $"{name}.out_proj", d, d);
        }
        void Deform(GroundingDinoNetwork<T>.Deformable a, string name)
        {
            Linear(a.Offsets, $"{name}.sampling_offsets", d, a.Heads * levels * points * 2);
            Linear(a.Weights, $"{name}.attention_weights", d, a.Heads * levels * points);
            Linear(a.Value, $"{name}.value_proj", d, d);
            Linear(a.Output, $"{name}.output_proj", d, d);
        }
        void Mlp(DenseLayer<T>[] layers, string name, int inputs, int outputs)
        {
            for (int i = 0; i < layers.Length; i++)
                Linear(layers[i], $"{name}.layers.{i}", i == 0 ? inputs : d, i == layers.Length - 1 ? outputs : d);
        }
        void Table(BiasFreeLinearLayer<T> layer, string name, params int[] shape)
            => TorchParameters.Linear(layer, 1, shape.Aggregate(1, (a, s) => a * s), source, name, shape);
        void Conv(ConvolutionalLayer<T> conv, string name, int inputs, int outputs, int kernel, bool bias)
            => TorchParameters.Conv2d(conv, source, $"{name}.weight", new[] { outputs, inputs, kernel, kernel }, bias ? $"{name}.bias" : null);

        TextEncoderMath<T>.LoadLinear(_engine, _clipProjection, c.TextHidden, c.ProjectionDim, source, "text_projection");
        Linear(_textProjection, "prompt.text", c.ProjectionDim, d);
        Linear(_boxProjection, "prompt.box", 4 * d, d);
        Linear(_pointProjection, "prompt.point", 2 * d, d);
        Linear(_boxQuery, "prompt.box_query", 2 * d, d);
        Linear(_pointQuery, "prompt.point_query", 2 * d, d);
        Table(_promptContent, "prompt.content", 2, d);
        for (int i = 0; i < _promptLayers.Length; i++)
        {
            Deform(_promptLayers[i].Attention, $"prompt.layers.{i}.cross_attn");
            Norm(_promptLayers[i].Norm, $"prompt.layers.{i}.norm");
        }
        Attention(_promptAttention, "prompt.self_attn");
        Norm(_promptAttentionNorm, "prompt.self_norm");
        Linear(_promptFc1, "prompt.fc1", d, c.PromptFfn);
        Linear(_promptFc2, "prompt.fc2", c.PromptFfn, d);
        Norm(_promptFinalNorm, "prompt.final_norm");
        Conv(_maskLateral, "mask.lateral", Detector.Backbone.OutChannels[0], d, 1, false);
        _maskLateralNorm.LoadAffine(source, "mask.lateral_norm.weight", "mask.lateral_norm.bias");
        Conv(_maskOutput, "mask.output", d, d, 3, false);
        _maskOutputNorm.LoadAffine(source, "mask.output_norm.weight", "mask.output_norm.bias");
        Conv(_maskFeatures, "mask.features", d, d, 1, true);
        Mlp(_maskEmbedding, "mask.embed", d, d);
        for (int h = 0; h < _keypointHeads.Length; h++)
        {
            var k = _keypointHeads[h];
            string n = $"keypoints.{h}";
            Table(k.Embeddings, $"{n}.embeddings", k.Count, d);
            Table(k.Sizes, $"{n}.sizes", k.Count, 2);
            Mlp(k.Centers, $"{n}.centers", d, 2 * k.Count);
            Mlp(k.Position, $"{n}.position", 2 * d, d);
            Mlp(k.Refinement, $"{n}.refinement", d, 2);
            Linear(k.Visibility, $"{n}.visibility", d, 1);
            for (int i = 0; i < k.Layers.Length; i++)
            {
                var layer = k.Layers[i];
                Attention(layer.SelfAttention, $"{n}.decoder.{i}.self_attn");
                Norm(layer.SelfNorm, $"{n}.decoder.{i}.self_norm");
                Deform(layer.ImageAttention, $"{n}.decoder.{i}.cross_attn");
                Norm(layer.ImageNorm, $"{n}.decoder.{i}.cross_norm");
                Linear(layer.Fc1, $"{n}.decoder.{i}.fc1", d, c.Detector.DecoderFfn);
                Linear(layer.Fc2, $"{n}.decoder.{i}.fc2", c.Detector.DecoderFfn, d);
                Norm(layer.FinalNorm, $"{n}.decoder.{i}.final_norm");
            }
        }
        if (_custom is not null) Table(_custom, "prompt.custom", c.CustomPrompts, d);
    }

    /// <summary>
    /// The parts DINO-X adds, started by the rules of what they are built from: deformable attention and box refinement as in
    /// Grounding DINO, the mask head's convolutions as in Mask2Former (Kaiming-uniform with a=1, zero bias), other linear layers
    /// Xavier-uniform with zero bias, tables N(0, 0.02²). Keypoint boxes start as large as their object's box.
    /// </summary>
    private void InitializeOwnParts(Random random)
    {
        var c = Configuration;
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        LoadOwnParts(TorchTensorSource.From((name, shape) =>
        {
            int count = shape.Aggregate(1, (a, s) => a * s);
            var values = new double[count];
            void Fill(Func<double> next)
            {
                for (int i = 0; i < count; i++) values[i] = next();
            }
            if (name.Contains("sampling_offsets"))
                return name.EndsWith(".bias", StringComparison.Ordinal)
                    ? GroundingDinoNetwork<T>.RayBias(c.Detector.DecoderHeads, c.Detector.Levels, c.Detector.DecoderPoints)
                    : values;
            if (name.EndsWith(".bias", StringComparison.Ordinal) || name.Contains("attention_weights")
                || name.EndsWith("refinement.layers.2.weight", StringComparison.Ordinal)) return values;
            if (name.Contains("norm") || name.EndsWith(".sizes", StringComparison.Ordinal)) Fill(() => 1.0);
            else if (name == "text_projection.weight") Fill(() => Math.Pow(c.TextHidden, -0.5) * Normal());
            else if (shape.Length == 4) Fill(() => (2 * random.NextDouble() - 1) * Math.Sqrt(3.0 / (shape[1] * shape[2] * shape[3])));
            else if (!name.EndsWith(".weight", StringComparison.Ordinal)) Fill(() => 0.02 * Normal());
            else Fill(() => (2 * random.NextDouble() - 1) * Math.Sqrt(6.0 / (shape[0] + shape[1])));
            return values;
        }));
    }
}
