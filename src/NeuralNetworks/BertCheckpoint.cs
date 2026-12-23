using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Loads a Hugging Face BERT encoder (<c>[bert.]embeddings.*</c>, <c>[bert.]encoder.layer.N.*</c>) into a
/// <see cref="BertEmbeddingLayer{T}"/> and its transformer blocks.
/// </summary>
/// <remarks>
/// The key projection's bias is not stored: it adds the same score to every key of a query, which the softmax cancels.
/// </remarks>
internal static class BertCheckpoint
{
    /// <summary>The folder holding a checkpoint, given the folder or a file inside it.</summary>
    public static string Folder(string path)
        => System.IO.Directory.Exists(path) ? path : System.IO.Path.GetDirectoryName(System.IO.Path.GetFullPath(path)) ?? path;

    /// <summary>"bert." for a checkpoint with a task head, "" for the encoder alone.</summary>
    public static string Prefix(TorchTensorSource source)
        => source.Contains("bert.embeddings.word_embeddings.weight") ? "bert." : "";

    public static void LoadEncoder<T>(IEngine engine, BertEmbeddingLayer<T> embedding, IReadOnlyList<TransformerEncoderBlock<T>> blocks,
        TorchTensorSource source, string prefix)
    {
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

        int h = embedding.WordEmbedding.EmbeddingDimension;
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
    }

    private static void LoadEmbedding<T>(IEngine engine, EmbeddingLayer<T> layer, TorchTensorSource source, string name)
    {
        var table = layer.GetMaterializedEmbeddingTable();
        source.CopyTo(name, new[] { layer.VocabularySize, layer.EmbeddingDimension }, table);
        engine.InvalidatePersistentTensor(table);
    }

    /// <summary>Loads a stored <c>weight [out, in]</c> into an <c>[in, out]</c> projection, and its bias if any.</summary>
    private static void LoadProjection<T>(IEngine engine, Tensor<T> weights, Tensor<T>? bias, TorchTensorSource source, string name,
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
