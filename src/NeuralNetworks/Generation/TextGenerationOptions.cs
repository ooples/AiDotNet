namespace AiDotNet.NeuralNetworks.Generation;

/// <summary>
/// How a model writes text: how long, how it picks each token, and when it stops. Every setting left <c>null</c> keeps the
/// value the model was published with.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A language model writes one token (a word or a piece of one) at a time. Leave everything
/// unset to get what the model's authors get. For more varied text set <see cref="Temperature"/> (about 0.7) or
/// <see cref="TopP"/> (about 0.9); for the same answer every time set <see cref="Temperature"/> to 0.</para>
/// <para>The meanings follow Hugging Face's <c>generate</c>. A setting that is out of range, or that would have no effect
/// next to the others, is an error rather than being ignored.</para>
/// </remarks>
public sealed class TextGenerationOptions
{
    /// <summary>The most tokens to write, the end token included.</summary>
    public int? MaxNewTokens { get; set; }

    /// <summary>The fewest tokens to write before the model may end its text.</summary>
    public int? MinNewTokens { get; set; }

    /// <summary>
    /// Whether tokens are drawn at random by their probability (<c>true</c>) or the likeliest are taken (<c>false</c>).
    /// Left <c>null</c>, setting <see cref="Temperature"/>, <see cref="TopK"/> or <see cref="TopP"/> turns drawing on;
    /// otherwise the model does what it was published with.
    /// </summary>
    public bool? Sample { get; set; }

    /// <summary>Divides the scores before drawing: below 1 is more predictable, above 1 more varied. 0 always takes the
    /// likeliest token.</summary>
    public double? Temperature { get; set; }

    /// <summary>Draws only from this many likeliest tokens; 0 turns the limit off.</summary>
    public int? TopK { get; set; }

    /// <summary>Draws only from the likeliest tokens that together reach this probability; 1 turns the limit off.</summary>
    public double? TopP { get; set; }

    /// <summary>How many candidate texts are followed at once (beam search); 1 follows a single text.</summary>
    public int? BeamCount { get; set; }

    /// <summary>Beam search divides a finished text's log-probability by its length to this power: above 0 favours longer
    /// texts, below 0 shorter ones.</summary>
    public double? LengthPenalty { get; set; }

    /// <summary>Whether beam search ends as soon as it has <see cref="BeamCount"/> finished texts, instead of when no
    /// better one is likely.</summary>
    public bool? StopBeamsEarly { get; set; }

    /// <summary>Lowers the scores of tokens that already occurred: 1 changes nothing, higher values repeat less.</summary>
    public double? RepetitionPenalty { get; set; }

    /// <summary>No run of this many tokens may occur twice; 0 turns the rule off.</summary>
    public int? NoRepeatNGramSize { get; set; }

    /// <summary>The seed of the random draws; the same seed gives the same text.</summary>
    public int? Seed { get; set; }

    /// <summary>Texts that end the generation. The result stops before the first one.</summary>
    public IReadOnlyList<string>? StopSequences { get; set; }

    /// <summary>The token ids that end the text, in place of the model's own; an empty list never ends early.</summary>
    public IReadOnlyList<int>? StopTokenIds { get; set; }

    /// <summary>For each written token, how many of the likeliest other tokens to report; 0 reports none. Only for the
    /// methods that return <see cref="GeneratedText"/>.</summary>
    public int? AlternativeTokenCount { get; set; }
}
