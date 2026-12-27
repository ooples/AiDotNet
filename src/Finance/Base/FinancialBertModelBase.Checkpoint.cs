using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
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
        int encoderEnd = EncoderLayerCount;
        int h = HiddenDimension;
        BertEncoderWeights<T>.Load(Engine, source, Layers.Take(encoderEnd).ToList(), h);

        var classifier = Layers.Skip(encoderEnd).OfType<DenseLayer<T>>().LastOrDefault();
        int numClasses = NumSentimentClasses;
        if (classifier is not null && source.ShapeOf("classifier.weight") is { Length: 2 } shape
            && shape[0] == numClasses && shape[1] == h)
        {
            TorchParameters.Linear(Engine, classifier, h, numClasses, source, "classifier.weight", "classifier.bias");
        }

        var labels = ReadClassLabels(directory, numClasses);
        if (labels is not null)
            SetClassLabels(labels);
    }

    /// <summary>Loads a checkpoint that is already open.</summary>
    /// <param name="source">The checkpoint.</param>
    /// <param name="labels">The names of the published classes, or null to keep a new, untrained classifier.</param>
    internal void LoadPublishedWeights(TorchTensorSource source, IReadOnlyList<string>? labels)
    {
        BertEncoderWeights<T>.Load(Engine, source, Layers.Take(EncoderLayerCount).ToList(), HiddenDimension);
        BertEncoderWeights<T>.LoadClassifier(
            Engine, source, Layers.OfType<DenseLayer<T>>().Last(), HiddenDimension, NumSentimentClasses, published: labels is not null);
        if (labels is not null) SetClassLabels(labels);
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
