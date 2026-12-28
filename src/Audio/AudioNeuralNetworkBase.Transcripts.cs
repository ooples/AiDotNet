using AiDotNet.Interfaces;
using AiDotNet.TextToSpeech;

namespace AiDotNet.Audio;

// Training a speech recognizer on recordings with their texts.
public abstract partial class AudioNeuralNetworkBase<T>
{
    /// <summary>
    /// The symbols a recognizer writes, in the order of their ids, or null for a model that is not trained on recordings
    /// with their texts through <c>AiModelBuilder.Build(samples)</c>.
    /// </summary>
    private protected virtual string[]? TranscriptVocabulary => null;

    /// <summary>Whether the model's own training objective takes one recording and the label ids of its text.</summary>
    internal bool TrainsOnTranscripts =>
        SupportsTraining && TranscriptVocabulary is not null && this is ITrainingObjectiveProvider<T>;

    /// <summary>
    /// Whether the objective gives every label a frame of its own, with a blank between equal neighbors, as CTC does. A
    /// transducer writes several labels in a frame, and an attention decoder has no alignment.
    /// </summary>
    internal virtual bool NeedsFramePerLabel => true;

    /// <summary>The longest recording the model reads whole, or null without a limit.</summary>
    internal int? LongestTranscribedSeconds => NativeWaveformMaxAudioLengthSeconds;

    /// <summary>
    /// The label ids <c>[length]</c> of a text, one per character. Upper case falls back to lower case, and punctuation the
    /// vocabulary lacks becomes a space, as in the usual transcripts for speech recognition.
    /// </summary>
    /// <exception cref="ArgumentException">The vocabulary lacks a letter, digit or sign of the text, or nothing is left.</exception>
    internal Tensor<T> TranscriptLabels(string text)
    {
        var vocabulary = TranscriptVocabulary
            ?? throw new NotSupportedException($"{GetType().Name.Split('`')[0]} has no vocabulary to write a text with.");
        int IdOf(string symbol) => Array.IndexOf(vocabulary, symbol);
        int space = IdOf("|") > 0 ? IdOf("|") : IdOf(" ");

        var ids = new List<int>();
        bool gap = false;
        foreach (char letter in text.Normalize(NormalizationForm.FormC).Replace('\u2019', '\''))
        {
            int id = char.IsWhiteSpace(letter) ? -1 : IdOf(letter.ToString());
            if (id < 0) id = char.IsWhiteSpace(letter) ? -1 : IdOf(char.ToLowerInvariant(letter).ToString());
            if (id <= 0 || id == space)
            {
                if (!char.IsWhiteSpace(letter) && !char.IsPunctuation(letter))
                    throw new ArgumentException(
                        $"The model's vocabulary has no '{letter}'. Write numbers and signs as words, or set the vocabulary of its options.", nameof(text));
                gap = true;
                continue;
            }

            if (gap && ids.Count > 0 && space > 0) ids.Add(space);
            gap = false;
            ids.Add(id);
        }

        if (ids.Count == 0) throw new ArgumentException("The text has no letter that the model's vocabulary contains.", nameof(text));
        return new Tensor<int>(ids.ToArray(), new[] { ids.Count }).Cast<T>();
    }

    /// <summary>Takes one training step of the model's own objective on a recording and its labels; returns the loss.</summary>
    internal T TrainOnTranscript(Tensor<T> recording, Tensor<T> labels)
    {
        Train(recording, labels);
        return LastLoss ?? NumOps.Zero;
    }
}

/// <summary>A recognizer's own objective on recordings with their texts, as the sample objective the builder trains.</summary>
internal sealed class TranscriptObjective<T> : ISampleObjectiveModel<T, TtsTrainingSample<T>>
{
    private readonly ITrainingObjectiveProvider<T> _objective;

    internal TranscriptObjective(AudioNeuralNetworkBase<T> recognizer)
    {
        Guard.NotNull(recognizer);
        Recognizer = recognizer;
        _objective = recognizer as ITrainingObjectiveProvider<T>
            ?? throw new ArgumentException($"{recognizer.GetType().Name} defines no objective for a recording and its text.", nameof(recognizer));
    }

    internal AudioNeuralNetworkBase<T> Recognizer { get; }

    public T Train(TtsTrainingSample<T> sample) => Recognizer.TrainOnTranscript(RecordingOf(sample), sample.Tokens);

    public T EvaluateTrainingObjective(TtsTrainingSample<T> sample) =>
        _objective.EvaluateTrainingObjective(RecordingOf(sample), sample.Tokens);

    private Tensor<T> RecordingOf(TtsTrainingSample<T> sample)
    {
        Guard.NotNull(sample);
        return sample.Audio ?? throw new ArgumentException(
            $"{Recognizer.GetType().Name} trains on recordings; set {nameof(sample.Audio)}.", nameof(sample));
    }
}
