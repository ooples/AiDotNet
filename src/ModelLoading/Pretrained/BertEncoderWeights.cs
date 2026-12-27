using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.ModelLoading.Pretrained;

/// <summary>Reads the weights of a published BERT into the layers <c>CreateFinancialBertEncoderLayers</c> makes.</summary>
/// <typeparam name="T">The numeric type of the weights.</typeparam>
internal static class BertEncoderWeights<T>
{
    /// <summary>What the names of the encoder's weights start with: <c>bert.</c> below a head, nothing without one.</summary>
    internal static string PrefixOf(TorchTensorSource source)
        => source.Contains("bert.embeddings.word_embeddings.weight") ? "bert." : "";

    /// <exception cref="InvalidOperationException">The layers cannot hold the checkpoint.</exception>
    internal static void Load(IEngine engine, TorchTensorSource source, List<ILayer<T>> encoder, int h)
    {
        string prefix = PrefixOf(source);
        var embedding = encoder.OfType<BertEmbeddingLayer<T>>().FirstOrDefault()
            ?? throw new InvalidOperationException("The encoder has no BertEmbeddingLayer to load the embeddings into.");
        var blocks = encoder.OfType<TransformerEncoderBlock<T>>().ToList();

        int stored = 0;
        while (source.Contains($"{prefix}encoder.layer.{stored}.attention.self.query.weight")) stored++;
        if (stored != blocks.Count)
            throw new InvalidOperationException(
                $"The checkpoint has {stored} encoder layers but the model has {blocks.Count}; set NumLayers to {stored}.");

        LoadEmbedding(engine, embedding.WordEmbedding, source, $"{prefix}embeddings.word_embeddings.weight");
        LoadEmbedding(engine, embedding.PositionEmbedding, source, $"{prefix}embeddings.position_embeddings.weight");
        LoadEmbedding(engine, embedding.TokenTypeEmbedding, source, $"{prefix}embeddings.token_type_embeddings.weight");
        TorchParameters.LayerNorm(engine, embedding.Normalization, source,
            $"{prefix}embeddings.LayerNorm.weight", $"{prefix}embeddings.LayerNorm.bias");

        for (int i = 0; i < blocks.Count; i++)
        {
            var block = blocks[i];
            string n = $"{prefix}encoder.layer.{i}";
            var attention = block.AttentionLayer as MultiHeadAttentionLayer<T>
                ?? throw new InvalidOperationException($"Block {i} does not use MultiHeadAttentionLayer.");
            LoadProjection(engine, attention.GetQueryWeights(), attention.GetQueryBias(), source, $"{n}.attention.self.query", h, h);
            LoadProjection(engine, attention.GetKeyWeights(), null, source, $"{n}.attention.self.key", h, h);
            LoadProjection(engine, attention.GetValueWeights(), attention.GetValueBias(), source, $"{n}.attention.self.value", h, h);
            LoadProjection(engine, attention.GetOutputWeights(), attention.GetOutputBias(), source,
                $"{n}.attention.output.dense", h, h);
            TorchParameters.LayerNorm(engine, (LayerNormalizationLayer<T>)block.Norm1Layer, source,
                $"{n}.attention.output.LayerNorm.weight", $"{n}.attention.output.LayerNorm.bias");
            TorchParameters.Linear(engine, (DenseLayer<T>)block.FfnUpLayer, h, block.FfnDim, source,
                $"{n}.intermediate.dense.weight", $"{n}.intermediate.dense.bias");
            TorchParameters.Linear(engine, (DenseLayer<T>)block.FfnDownLayer, block.FfnDim, h, source,
                $"{n}.output.dense.weight", $"{n}.output.dense.bias");
            TorchParameters.LayerNorm(engine, (LayerNormalizationLayer<T>)block.Norm2Layer, source,
                $"{n}.output.LayerNorm.weight", $"{n}.output.LayerNorm.bias");
        }

        // The pooler is the dense layer after the [CLS] slice.
        int slice = encoder.FindIndex(layer => layer is SequenceTokenSliceLayer<T>);
        if (slice >= 0 && slice + 1 < encoder.Count && encoder[slice + 1] is DenseLayer<T> pooler
            && source.Contains($"{prefix}pooler.dense.weight"))
        {
            TorchParameters.Linear(engine, pooler, h, h, source, $"{prefix}pooler.dense.weight", $"{prefix}pooler.dense.bias");
        }
    }

    /// <summary>Reads the published classifier, or gives a new one its weights when there are none to read.</summary>
    internal static void LoadClassifier(IEngine engine, TorchTensorSource source, DenseLayer<T> classifier, int h, int classes, bool published)
    {
        if (published)
        {
            TorchParameters.Linear(engine, classifier, h, classes, source, "classifier.weight", "classifier.bias");
            return;
        }

        // Its size is known only from an input, and the last layer is recognized by its weights.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        classifier.Forward(new Tensor<T>(new[] { 1, h }));
    }

    private static void LoadEmbedding(IEngine engine, EmbeddingLayer<T> layer, TorchTensorSource source, string name)
    {
        var table = layer.GetTrainableParameters();
        if (table.Count != 1 || table[0].Rank != 2)
            throw new InvalidOperationException($"Cannot load {name}: the embedding table is not a single matrix.");
        source.CopyTo(name, new[] { table[0].Shape[0], table[0].Shape[1] }, table[0]);
        engine.InvalidatePersistentTensor(table[0]);
    }

    /// <summary>Loads a stored <c>weight [out, in]</c> into an <c>[in, out]</c> projection, and its bias if any.</summary>
    private static void LoadProjection(IEngine engine, Tensor<T> weights, Tensor<T>? bias, TorchTensorSource source, string name,
        int inputs, int outputs)
    {
        source.CopyTransposedTo($"{name}.weight", new[] { outputs, inputs }, outputs, inputs, weights);
        engine.InvalidatePersistentTensor(weights);
        if (bias is null)
            return;
        source.CopyTo($"{name}.bias", new[] { outputs }, bias);
        engine.InvalidatePersistentTensor(bias);
    }
}
