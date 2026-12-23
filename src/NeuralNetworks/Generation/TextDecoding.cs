namespace AiDotNet.NeuralNetworks.Generation;

/// <summary>
/// The settings of one generation, resolved: what the caller set, and the model's published value for the rest.
/// </summary>
internal sealed record TextDecoding
{
    public int MaxNewTokens { get; init; } = 20;
    public int MinNewTokens { get; init; }
    public bool Sample { get; init; }
    public double Temperature { get; init; } = 1.0;
    public int TopK { get; init; }
    public double TopP { get; init; } = 1.0;
    public int BeamCount { get; init; } = 1;
    public double LengthPenalty { get; init; } = 1.0;
    public bool StopBeamsEarly { get; init; }
    public double RepetitionPenalty { get; init; } = 1.0;
    public int NoRepeatNGramSize { get; init; }
    public int? Seed { get; init; }
    public IReadOnlyList<string> StopSequences { get; init; } = Array.Empty<string>();
    public IReadOnlyCollection<int> StopTokenIds { get; init; } = Array.Empty<int>();
    public int AlternativeTokenCount { get; init; }

    /// <summary>Resolves a caller's options against the model's.</summary>
    /// <param name="options">The caller's options, or null.</param>
    /// <param name="published">The model's published settings. Its sampling values may be set although it does not sample by
    /// default: they then apply when the caller asks for sampling.</param>
    /// <param name="endTokenIds">The token ids that end the model's text.</param>
    /// <param name="count">How many texts are asked for.</param>
    /// <param name="room">How many tokens the model can still read after the prompt.</param>
    /// <param name="reportsTokens">Whether the caller gets the tokens, so that alternatives can be reported.</param>
    public static TextDecoding Resolve(TextGenerationOptions? options, TextGenerationOptions published,
        IReadOnlyCollection<int> endTokenIds, int count, int room, bool reportsTokens)
    {
        if (count <= 0) throw new ArgumentOutOfRangeException(nameof(count), count, "At least one text must be asked for.");
        if (room <= 0) throw new ArgumentException("The prompt fills the model's whole context, so no token can be written.");
        var o = options ?? new TextGenerationOptions();
        Check(o);

        if (o.MaxNewTokens is { } asked && asked > room)
            throw Invalid(nameof(o.MaxNewTokens), $"is {asked}, but after the prompt the model has room for only {room} tokens");
        int max = o.MaxNewTokens ?? Math.Min(published.MaxNewTokens ?? 20, room);
        if (o.MinNewTokens > max)
            throw Invalid(nameof(o.MinNewTokens), $"({o.MinNewTokens}) is above the most tokens to write ({max})");

        bool wantsDraws = o.Temperature > 0 || o.TopK is not null || o.TopP is not null;
        if (o.Temperature == 0 && o.Sample == true)
            throw Invalid(nameof(o.Temperature), "0 always takes the likeliest token, so it cannot be combined with Sample = true");
        bool sample = o.Sample ?? (o.Temperature != 0 && (wantsDraws || published.Sample == true));
        if (!sample)
        {
            if (wantsDraws) throw Invalid("Temperature, TopK and TopP", "only apply to sampling, which is off");
            if (o.Seed is not null)
                throw Invalid(nameof(o.Seed), "has no effect: the likeliest tokens are taken. Set Sample to draw at random");
        }

        int beams = o.BeamCount ?? published.BeamCount ?? 1;
        if (beams == 1)
        {
            if (o.LengthPenalty is not null) throw Invalid(nameof(o.LengthPenalty), "only applies to beam search; set BeamCount above 1");
            if (o.StopBeamsEarly is not null) throw Invalid(nameof(o.StopBeamsEarly), "only applies to beam search; set BeamCount above 1");
        }
        if (beams > 1 && count > beams)
            throw new ArgumentException($"{count} texts need at least {count} beams, but there are {beams}. Raise {nameof(BeamCount)}.");
        if (beams == 1 && count > 1 && !sample)
            throw new ArgumentException(
                $"Taking the likeliest token gives one text, not {count}. Set {nameof(Sample)} to true, or {nameof(BeamCount)} to at least {count}.");
        if (o.AlternativeTokenCount > 0 && !reportsTokens)
            throw Invalid(nameof(o.AlternativeTokenCount), "needs a method that returns the tokens (AnswerAlternatives, GenerateTextAlternatives)");

        return new TextDecoding
        {
            MaxNewTokens = max,
            MinNewTokens = Math.Min(o.MinNewTokens ?? published.MinNewTokens ?? 0, max),
            Sample = sample,
            Temperature = o.Temperature ?? published.Temperature ?? 1.0,
            TopK = o.TopK ?? published.TopK ?? 0,
            TopP = o.TopP ?? published.TopP ?? 1.0,
            BeamCount = beams,
            LengthPenalty = o.LengthPenalty ?? published.LengthPenalty ?? 1.0,
            StopBeamsEarly = o.StopBeamsEarly ?? published.StopBeamsEarly ?? false,
            RepetitionPenalty = o.RepetitionPenalty ?? published.RepetitionPenalty ?? 1.0,
            NoRepeatNGramSize = o.NoRepeatNGramSize ?? published.NoRepeatNGramSize ?? 0,
            Seed = o.Seed ?? published.Seed,
            StopSequences = o.StopSequences ?? published.StopSequences ?? Array.Empty<string>(),
            StopTokenIds = o.StopTokenIds is { } ids ? new HashSet<int>(ids) : endTokenIds,
            AlternativeTokenCount = o.AlternativeTokenCount ?? 0,
        };
    }

    private static void Check(TextGenerationOptions o)
    {
        static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
        if (o.MaxNewTokens <= 0) throw Invalid(nameof(o.MaxNewTokens), "must be positive");
        if (o.MinNewTokens < 0) throw Invalid(nameof(o.MinNewTokens), "must not be negative");
        if (o.Temperature is { } temperature && (!Finite(temperature) || temperature < 0))
            throw Invalid(nameof(o.Temperature), "must be 0 or a positive number");
        if (o.TopK < 0) throw Invalid(nameof(o.TopK), "must not be negative");
        if (o.TopP is { } topP && !(topP > 0 && topP <= 1)) throw Invalid(nameof(o.TopP), "must be above 0 and at most 1");
        if (o.BeamCount <= 0) throw Invalid(nameof(o.BeamCount), "must be positive");
        if (o.LengthPenalty is { } length && !Finite(length)) throw Invalid(nameof(o.LengthPenalty), "must be a finite number");
        if (o.RepetitionPenalty is { } repetition && (!Finite(repetition) || repetition <= 0))
            throw Invalid(nameof(o.RepetitionPenalty), "must be positive");
        if (o.NoRepeatNGramSize < 0) throw Invalid(nameof(o.NoRepeatNGramSize), "must not be negative");
        if (o.AlternativeTokenCount < 0) throw Invalid(nameof(o.AlternativeTokenCount), "must not be negative");
        if (o.StopSequences is { } stops && stops.Any(string.IsNullOrEmpty)) throw Invalid(nameof(o.StopSequences), "must not hold an empty text");
        if (o.StopTokenIds is { } ids && ids.Any(id => id < 0)) throw Invalid(nameof(o.StopTokenIds), "must not hold a negative id");
    }

    private static ArgumentException Invalid(string setting, string problem) =>
        new($"{nameof(TextGenerationOptions)}: {setting} {problem}.", "options");
}
