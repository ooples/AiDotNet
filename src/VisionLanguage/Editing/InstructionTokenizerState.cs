using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.VisionLanguage.Editing;

/// <summary>
/// The declarative state of an instruction-editing model's custom tokenizer: its vocabulary, special tokens and
/// algorithm settings. It is saved with the model and rebuilds a tokenizer that produces the same ids.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="ITokenizer"/> is a service interface with no serialized form, so the model keeps this plain record of
/// it instead. The record is complete only for tokenizer types whose behaviour is fully determined by their
/// construction arguments: <see cref="WordPieceTokenizer"/>, <see cref="SentencePieceTokenizer"/> and
/// <see cref="CharacterTokenizer"/>, matched by exact type, since a subclass can change how text is split.
/// <see cref="From"/> rejects any other tokenizer, so an edit model never saves a tokenizer it cannot restore.
/// </para>
/// <para>
/// Every member is public and settable so the generated model state can write and read this record.
/// </para>
/// </remarks>
internal sealed class InstructionTokenizerState
{
    /// <summary>The tokenizer algorithm: <c>WordPiece</c>, <c>SentencePiece</c> or <c>Character</c>.</summary>
    public string Kind { get; set; } = string.Empty;

    /// <summary>Every token and its id.</summary>
    public Dictionary<string, int> TokenToId { get; set; } = new();

    /// <summary>The token the vocabulary maps unknown input to.</summary>
    public string VocabularyUnkToken { get; set; } = "[UNK]";

    public string UnkToken { get; set; } = "[UNK]";

    public string PadToken { get; set; } = "[PAD]";

    public string ClsToken { get; set; } = "[CLS]";

    public string SepToken { get; set; } = "[SEP]";

    public string MaskToken { get; set; } = "[MASK]";

    public string BosToken { get; set; } = "[BOS]";

    public string EosToken { get; set; } = "[EOS]";

    public List<string> AdditionalSpecialTokens { get; set; } = new();

    /// <summary>SentencePiece's piece scores.</summary>
    public Dictionary<string, double> PieceScores { get; set; } = new();

    /// <summary>SentencePiece: whether whitespace is carried as the ▁ symbol.</summary>
    public bool TreatWhitespaceAsSpecialToken { get; set; }

    /// <summary>WordPiece's continuing-subword prefix.</summary>
    public string ContinuingSubwordPrefix { get; set; } = "##";

    /// <summary>WordPiece's longest word before it becomes the unknown token.</summary>
    public int MaxInputCharsPerWord { get; set; } = 100;

    /// <summary>WordPiece and Character: whether text is lower-cased.</summary>
    public bool Lowercase { get; set; }

    /// <summary>WordPiece: whether accents are stripped.</summary>
    public bool StripAccents { get; set; }

    /// <summary>Character: whether whitespace characters are tokens.</summary>
    public bool IncludeWhitespace { get; set; }

    private const string WordPieceKind = "WordPiece";
    private const string SentencePieceKind = "SentencePiece";
    private const string CharacterKind = "Character";

    /// <summary>Records <paramref name="tokenizer"/>, or throws when its type cannot be rebuilt from a record.</summary>
    /// <exception cref="NotSupportedException">The tokenizer is not one of the supported types.</exception>
    public static InstructionTokenizerState From(ITokenizer tokenizer)
    {
        if (tokenizer is null) throw new ArgumentNullException(nameof(tokenizer));
        var state = new InstructionTokenizerState();
        var type = tokenizer.GetType();
        if (type == typeof(WordPieceTokenizer))
        {
            var wordPiece = (WordPieceTokenizer)tokenizer;
            state.Kind = WordPieceKind;
            state.ContinuingSubwordPrefix = wordPiece.ContinuingSubwordPrefix;
            state.MaxInputCharsPerWord = wordPiece.MaxInputCharsPerWord;
            state.Lowercase = wordPiece.Lowercase;
            state.StripAccents = wordPiece.StripAccents;
        }
        else if (type == typeof(SentencePieceTokenizer))
        {
            var sentencePiece = (SentencePieceTokenizer)tokenizer;
            state.Kind = SentencePieceKind;
            state.PieceScores = new Dictionary<string, double>(
                sentencePiece.PieceScores.ToDictionary(pair => pair.Key, pair => pair.Value), StringComparer.Ordinal);
            state.TreatWhitespaceAsSpecialToken = sentencePiece.TreatWhitespaceAsSpecialToken;
        }
        else if (type == typeof(CharacterTokenizer))
        {
            var character = (CharacterTokenizer)tokenizer;
            state.Kind = CharacterKind;
            state.Lowercase = character.Lowercase;
            state.IncludeWhitespace = character.IncludeWhitespace;
        }
        else
        {
            throw new NotSupportedException(
                $"An instruction tokenizer of type {type.FullName} cannot be saved with the model. Use a " +
                $"{nameof(WordPieceTokenizer)}, {nameof(SentencePieceTokenizer)} or {nameof(CharacterTokenizer)}, " +
                "whose vocabulary and settings are its complete state, or leave InstructionTokenizer null for the " +
                "built-in byte tokenizer.");
        }

        state.TokenToId = tokenizer.Vocabulary.TokenToId.ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal);
        var specials = tokenizer.SpecialTokens;
        state.VocabularyUnkToken = tokenizer.Vocabulary is Tokenization.Vocabulary.Vocabulary vocabulary
            ? vocabulary.UnkToken
            : specials.UnkToken;
        state.UnkToken = specials.UnkToken;
        state.PadToken = specials.PadToken;
        state.ClsToken = specials.ClsToken;
        state.SepToken = specials.SepToken;
        state.MaskToken = specials.MaskToken;
        state.BosToken = specials.BosToken;
        state.EosToken = specials.EosToken;
        state.AdditionalSpecialTokens = new List<string>(specials.AdditionalSpecialTokens);
        return state;
    }

    /// <summary>Rebuilds the recorded tokenizer.</summary>
    /// <exception cref="InvalidOperationException">The record names no supported tokenizer type.</exception>
    public ITokenizer ToTokenizer()
    {
        var vocabulary = new Tokenization.Vocabulary.Vocabulary(
            new Dictionary<string, int>(TokenToId, StringComparer.Ordinal), VocabularyUnkToken);
        var specials = new SpecialTokens
        {
            UnkToken = UnkToken,
            PadToken = PadToken,
            ClsToken = ClsToken,
            SepToken = SepToken,
            MaskToken = MaskToken,
            BosToken = BosToken,
            EosToken = EosToken,
            AdditionalSpecialTokens = new List<string>(AdditionalSpecialTokens),
        };
        return Kind switch
        {
            WordPieceKind => new WordPieceTokenizer(vocabulary, specials, ContinuingSubwordPrefix, MaxInputCharsPerWord,
                Lowercase, StripAccents),
            SentencePieceKind => new SentencePieceTokenizer(vocabulary,
                new Dictionary<string, double>(PieceScores, StringComparer.Ordinal), specials, TreatWhitespaceAsSpecialToken),
            CharacterKind => new CharacterTokenizer(vocabulary, specials, Lowercase, IncludeWhitespace),
            _ => throw new InvalidOperationException($"The saved instruction tokenizer has an unknown kind '{Kind}'."),
        };
    }
}
