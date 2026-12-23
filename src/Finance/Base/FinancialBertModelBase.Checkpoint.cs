using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Finance.Base;

public abstract partial class FinancialBertModelBase<T>
{
    /// <summary>
    /// Loads a Hugging Face BERT checkpoint (<c>BertModel</c>, <c>BertForMaskedLM</c> or
    /// <c>BertForSequenceClassification</c> safetensors) into the encoder and, when the checkpoint has a classifier of
    /// the head's size, into the head.
    /// </summary>
    /// <param name="path">The checkpoint folder, or a file inside it.</param>
    /// <remarks>
    /// <para>
    /// Names follow the released checkpoints: <c>[bert.]embeddings.*</c>, <c>[bert.]encoder.layer.N.*</c>,
    /// <c>[bert.]pooler.dense</c> and <c>classifier</c>. A checkpoint without a pooler or classifier (a masked-language
    /// model) leaves those layers at their initialization, the usual start of fine-tuning. The key projection's bias is
    /// not stored: it adds the same score to every key of a query, which the softmax cancels.
    /// </para>
    /// <para>
    /// Class names come from the checkpoint's <c>config.json</c> <c>id2label</c> when it declares as many as the head
    /// predicts.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">The layers cannot hold the checkpoint: a Pre-LN stack, a different
    /// number of blocks, or no BERT embedding layer.</exception>
    private void LoadPretrainedCheckpointCore(string path)
    {
        if (BertOptions.NormPlacement != TransformerNormPlacement.PostNorm)
            throw new InvalidOperationException(
                "A BERT checkpoint holds a Post-LN encoder; set NormPlacement to PostNorm to load it.");

        string directory = CheckpointDirectory(path);
        using var source = TorchCheckpointFile.OpenDirectory(directory);
        string prefix = source.Contains("bert.embeddings.word_embeddings.weight") ? "bert." : "";

        int encoderEnd = EncoderLayerCount;
        var encoder = Layers.Take(encoderEnd).ToList();
        var embedding = encoder.OfType<BertEmbeddingLayer<T>>().FirstOrDefault()
            ?? throw new InvalidOperationException("The encoder has no BertEmbeddingLayer to load the embeddings into.");
        var blocks = encoder.OfType<TransformerEncoderBlock<T>>().ToList();

        BertCheckpoint.LoadEncoder(Engine, embedding, blocks, source, prefix);
        int h = HiddenDimension;
        var engine = Engine;

        // The pooler is the dense layer after the [CLS] slice.
        int slice = encoder.FindIndex(layer => layer is SequenceTokenSliceLayer<T>);
        if (slice >= 0 && slice + 1 < encoder.Count && encoder[slice + 1] is DenseLayer<T> pooler
            && source.Contains($"{prefix}pooler.dense.weight"))
        {
            TorchParameters.Linear(engine, pooler, h, h, source, $"{prefix}pooler.dense.weight", $"{prefix}pooler.dense.bias");
        }

        var classifier = Layers.Skip(encoderEnd).OfType<DenseLayer<T>>().LastOrDefault();
        int numClasses = NumSentimentClasses;
        if (classifier is not null && source.ShapeOf("classifier.weight") is { Length: 2 } shape
            && shape[0] == numClasses && shape[1] == h)
        {
            TorchParameters.Linear(engine, classifier, h, numClasses, source, "classifier.weight", "classifier.bias");
        }

        var labels = ReadClassLabels(directory, numClasses);
        if (labels is not null)
            SetClassLabels(labels);
    }

    /// <summary>The checkpoint's <c>id2label</c> class names, when it declares exactly <paramref name="numClasses"/>.</summary>
    private static string[]? ReadClassLabels(string directory, int numClasses)
    {
        string configPath = System.IO.Path.Combine(directory, "config.json");
        if (!System.IO.File.Exists(configPath))
            return null;
        if (JObject.Parse(System.IO.File.ReadAllText(configPath))["id2label"] is not JObject id2label
            || id2label.Count != numClasses)
            return null;
        var labels = new string[numClasses];
        foreach (var pair in id2label.Properties())
        {
            if (!int.TryParse(pair.Name, System.Globalization.NumberStyles.Integer,
                    System.Globalization.CultureInfo.InvariantCulture, out int index)
                || index < 0 || index >= numClasses)
                return null;
            labels[index] = pair.Value.ToString().ToLowerInvariant();
        }

        return labels.Any(string.IsNullOrEmpty) ? null : labels;
    }
}
