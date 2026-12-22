using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.VisionLanguage.Editing;

/// <summary>
/// The conversation SmartEdit's language model reads and answers: Vicuna's format with a system message about editing, a
/// request that holds the image and the instruction, and an answer that ends in the image tokens.
/// </summary>
/// <remarks>
/// The wording is the official code's (<c>conversation_v01.py</c>, template <c>vicuna_v1.3</c>, and
/// <c>data/ConversationTemplateEditing_use.txt</c>), because published weights were trained on it.
/// </remarks>
internal sealed class SmartEditConversation
{
    private const string SystemMessage = "A chat between a curious user and an artificial intelligence assistant. The assistant can generate ";

    private const string SystemAfterImageWord =
        ". The assistant needs to conduct the image to image translation task based on given image and text information. "
        + "The assistant gives helpful, detailed, and polite answers to the user's questions. USER: ";

    private const string Caption = "[cap]";

    // Requests, with the place of the quoted instruction, and the answers up to the image tokens.
    private static readonly (string Request, string Answer)[] Templates =
    {
        ("Could you produce an image based on the previous image and text description [cap]?",
            "Certainly, I can create the image you requested"),
        ("Please generate an image that corresponds to the previous image and text description [cap].",
            "Sure, I can generate the image you're looking for"),
        ("Can you create an image that represents the previous image and text description [cap]?",
            "Of course, I have created the image you requested"),
        ("I'm looking for a new image that matches the conditional image and caption [cap].",
            "Understood, the image you need is"),
        ("Please provide me with an image that corresponds to the conditional image and caption [cap].",
            "Sure, here is the image that corresponds to the conditional image and caption"),
        ("Could you create an image that matches the conditional image and caption [cap]?",
            "Absolutely, I have created the image that matches the conditional image and caption"),
        ("Can you make a visual based on the prior image and caption [cap]?",
            "Yes, I can make the visual you requested"),
        ("Please generate a visual that corresponds to the prior image and caption [cap].",
            "Of course, I can generate the visual you're looking for"),
        ("I need an image that represents the prior image and caption [cap]. Can you create it?",
            "Certainly, I have created the image that represents the prior image and caption"),
        ("Please provide me with an image that depicts the former image and concept [cap].",
            "Sure, here is the image that depicts the former image and concept"),
        ("Can you create an image that represents the former image and concept [cap]?",
            "Absolutely, I have created the image that represents the former image and concept"),
        ("I'm looking for an image that captures the former image and concept [cap]. Can you make it?",
            "Yes, I have created the image that captures the former image and concept"),
        ("Could you create a graphic that matches the earlier visual and description [cap]?",
            "Of course, I can create the matching graphic you're looking for"),
        ("Please generate a graphic that corresponds to the earlier visual and description [cap].",
            "Certainly, I can generate the graphic you requested"),
        ("I need a graphic that goes with the earlier visual and description [cap]. Can you create it?",
            "Yes, I have created the graphic that goes with the earlier visual and description"),
        ("Can you design an image according to the older visual and idea [cap]?",
            "Yes, I can design the image you requested"),
        ("Please create an image that corresponds to the older visual and idea [cap].",
            "Sure, I can create the image you're looking for"),
        ("I need an image that represents the older visual and idea [cap]. Can you design it?",
            "Absolutely, I have designed the image that represents the older visual and idea"),
        ("Please create a visual representation using the past graphic and theme [cap].",
            "Understood, the visual representation you requested is"),
        ("Can you generate a visual representation that uses the past graphic and theme [cap]?",
            "Yes, I have generated the visual representation you requested"),
        ("I'm looking for a visual representation that uses the past graphic and theme [cap]. Can you create it?",
            "Certainly, I have created the visual representation you requested"),
        ("Could you create an image that conveys the previous visual and notion of [cap]?",
            "Of course, I have created the image that conveys the previous visual and notion you requested"),
        ("Please generate an image that represents the previous visual and notion of [cap].",
            "Yes, I can generate the image you're looking for"),
        ("I need an image that embodies the previous visual and notion of [cap]. Can you create it?",
            "Certainly, I have created the image that embodies the previous visual and notion of"),
        ("Can you create an image that embodies the preceding picture and idea [cap]?",
            "Certainly, I have created the image that embodies the preceding picture and idea"),
        ("I'm looking for an image that captures the preceding picture and idea [cap]. Can you generate it?",
            "Yes, I have generated the image that captures the preceding picture and idea"),
        ("Please provide me with an image that represents the preceding picture and idea [cap].",
            "Of course, here is the image that represents the preceding picture and idea"),
        ("Could you design a visual that captures the former picture and message [cap]?",
            "Yes, I can design the visual that captures the former picture and message"),
        ("Please generate a visual that represents the former picture and message [cap].",
            "Certainly, I can generate the visual you're looking for"),
        ("I need a visual that embodies the former picture and message [cap]. Can you design it?",
            "Of course, I have designed the visual that embodies the former picture and message"),
    };

    private SmartEditConversation(int[] before, int[] after, int[] answer, int endToken)
    {
        Before = before;
        After = after;
        Answer = answer;
        EndToken = endToken;
    }

    /// <summary>How many wordings there are.</summary>
    public static int TemplateCount => Templates.Length;

    /// <summary>The tokens before the image.</summary>
    public int[] Before { get; }

    /// <summary>The tokens from the image to where the model answers.</summary>
    public int[] After { get; }

    /// <summary>The answer the model learns: words, every image token and <see cref="EndToken"/>.</summary>
    public int[] Answer { get; }

    /// <summary>The token that ends an answer.</summary>
    public int EndToken { get; }

    /// <summary>Tokenizes the conversation about <paramref name="instruction"/>.</summary>
    /// <param name="instruction">What to change in the image.</param>
    /// <param name="template">The wording, 0 to <see cref="TemplateCount"/> - 1.</param>
    /// <param name="tokenizer">The language model's tokenizer, or null for the UTF-8 byte tokenizer.</param>
    /// <param name="network">The ids of SmartEdit's own tokens.</param>
    public static SmartEditConversation Create<T>(string instruction, int template, ITokenizer? tokenizer, SmartEditNetwork<T> network)
    {
        if (string.IsNullOrWhiteSpace(instruction))
            throw new ArgumentException("An editing instruction cannot be empty.", nameof(instruction));
        int vocabulary = network.Configuration.Vocabulary;
        int[] Tokens(string text)
        {
            if (tokenizer is null) return InstructionEditGuidance<T>.ByteIds(text, vocabulary);
            var ids = tokenizer.Encode(text, new EncodingOptions { AddSpecialTokens = false }).TokenIds;
            return ids.All(id => id >= 0 && id < vocabulary)
                ? ids.ToArray()
                : throw new InvalidOperationException($"The instruction tokenizer gives ids outside the vocabulary of {vocabulary} (VocabSize).");
        }
        var (start, end) = tokenizer is null ? (0, 0) : Limits(tokenizer);
        var (request, answer) = Templates[template];
        int caption = request.IndexOf(Caption, StringComparison.Ordinal);
        string opening = request.Substring(0, caption) + "\"", closing = instruction + "\"" + request.Substring(caption + Caption.Length) + " ASSISTANT:";
        return new SmartEditConversation(
            new[] { start }.Concat(Tokens(SystemMessage)).Concat(new[] { network.ImageWord }).Concat(Tokens(SystemAfterImageWord + opening))
                .Concat(new[] { network.ImageStart }).ToArray(),
            new[] { network.ImageEnd }.Concat(Tokens(closing)).ToArray(),
            Tokens(answer).Concat(Enumerable.Range(network.FirstImageToken, network.Configuration.ImageTokens)).Concat(new[] { end }).ToArray(),
            end);
    }

    // The tokens that open a text and end an answer. A tokenizer of the BERT kind has its classifier and separator tokens.
    private static (int Start, int End) Limits(ITokenizer tokenizer)
    {
        var ids = tokenizer.Vocabulary.TokenToId;
        var special = tokenizer.SpecialTokens;
        int Find(string token, string otherwise, string role) =>
            ids.TryGetValue(token, out int id) || ids.TryGetValue(otherwise, out id)
                ? id
                : throw new InvalidOperationException(
                    $"The instruction tokenizer's vocabulary has no {role} token: neither '{token}' nor '{otherwise}'.");
        return (Find(special.BosToken, special.ClsToken, "beginning"), Find(special.EosToken, special.SepToken, "end"));
    }
}
