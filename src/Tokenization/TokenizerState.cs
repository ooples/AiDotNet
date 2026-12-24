using System.IO.Compression;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.CodeTokenization;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.Tokenization.Specialized;
using Newtonsoft.Json;

namespace AiDotNet.Tokenization;

/// <summary>
/// A tokenizer as data: what a model stores of it, and what builds one that gives the same ids. A tokenizer read from
/// published files is stored as those files; one built from a vocabulary as its vocabulary, special tokens and settings.
/// </summary>
/// <remarks>
/// <para>
/// Only the library's own tokenizers can be stored, matched by exact type, since a subclass can split text otherwise.
/// <see cref="Kind"/> chooses from a fixed list: a file cannot name a type to create, nor a file to open.
/// </para>
/// <para>
/// Every member is public and settable, and added members have defaults, so the generated model state can write this record
/// and read those of earlier releases.
/// </para>
/// </remarks>
internal sealed class TokenizerState
{
    /// <summary>Which of the library's tokenizers this is, one of the constants below.</summary>
    public string Kind { get; set; } = string.Empty;

    /// <summary>Every token and its id; for a tokenizer read from files, only the tokens added since.</summary>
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

    /// <summary>The settings of the other kinds, each as JSON under its name.</summary>
    public Dictionary<string, string> Settings { get; set; } = new();

    /// <summary>The files the tokenizer was read from, by name: gzip data as Base64.</summary>
    public Dictionary<string, string> Files { get; set; } = new();

    private const string FilesKind = "Files";
    private const string SentencePieceModelKind = "SentencePieceModel";
    private const string BpeKind = "Bpe";
    private const string UnigramKind = "Unigram";
    private const string CodeKind = "Code";
    private const string MidiKind = "Midi";
    private const string PhonemeKind = "Phoneme";
    private const string CustomKind = "Custom";
    private const string WordPieceKind = "WordPiece";
    private const string SentencePieceKind = "SentencePiece";
    private const string CharacterKind = "Character";

    // Whether the scores or rules are looked up in any case.
    private const string IgnoreCase = "ignoreCase";

    // Whether the vocabulary was emptied after it was read, so that the record holds all of it.
    private const string VocabularyCleared = "vocabularyCleared";

    /// <summary>Whether the model used a tokenizer of the user's own, which a file cannot hold.</summary>
    internal bool IsCustom => Kind == CustomKind;

    /// <summary>The type of a tokenizer that could not be stored, for the message that asks for it.</summary>
    internal string CustomType => Get<string>("type");

    /// <summary>Records <paramref name="tokenizer"/>, or throws when its type cannot be rebuilt from a record.</summary>
    /// <exception cref="NotSupportedException">The tokenizer is not one of the library's own.</exception>
    public static TokenizerState From(ITokenizer tokenizer)
    {
        var state = Record(tokenizer);
        return state.IsCustom
            ? throw new NotSupportedException(
                $"A tokenizer of type {state.CustomType} cannot be saved with the model. Use one of the library's own, "
                + "whose files or vocabulary and settings are its complete state.")
            : state;
    }

    /// <summary>Records <paramref name="tokenizer"/>; of a type that is not the library's own, only the name.</summary>
    public static TokenizerState Record(ITokenizer tokenizer)
    {
        if (tokenizer is null) throw new ArgumentNullException(nameof(tokenizer));
        var state = new TokenizerState();
        TokenizerState Unsupported(Type type)
        {
            state.Kind = CustomKind;
            state.Set("type", type.FullName ?? type.Name);
            return state;
        }
        if (tokenizer.Vocabulary.GetType() != typeof(Vocabulary.Vocabulary))
            return Unsupported(tokenizer.Vocabulary.GetType());
        static bool Known(IEqualityComparer<string> comparer) => comparer.Equals(EqualityComparer<string>.Default)
            || comparer.Equals(StringComparer.Ordinal) || comparer.Equals(StringComparer.OrdinalIgnoreCase);
        // Both tokenizers keep their caller's dictionary, and look pieces up as it does.
        static IEqualityComparer<string> ComparerOf(IReadOnlyDictionary<string, double> scores) =>
            scores is Dictionary<string, double> dictionary ? dictionary.Comparer : EqualityComparer<string>.Default;
        switch (tokenizer)
        {
            case Core.TokenizerBase { Files: { } files }:
                state.Kind = FilesKind;
                state.Files = files.Compressed.ToDictionary(pair => pair.Key, pair => Convert.ToBase64String(pair.Value), StringComparer.Ordinal);
                state.Set("firstFreeId", files.FirstFreeId);
                break;
            case WordPieceTokenizer wordPiece when Exactly<WordPieceTokenizer>():
                state.Kind = WordPieceKind;
                state.ContinuingSubwordPrefix = wordPiece.ContinuingSubwordPrefix;
                state.MaxInputCharsPerWord = wordPiece.MaxInputCharsPerWord;
                state.Lowercase = wordPiece.Lowercase;
                state.StripAccents = wordPiece.StripAccents;
                break;
            case SentencePieceTokenizer sentencePiece when Exactly<SentencePieceTokenizer>():
                if (!Known(ComparerOf(sentencePiece.PieceScores))) return Unsupported(ComparerOf(sentencePiece.PieceScores).GetType());
                state.Kind = SentencePieceKind;
                state.Set(IgnoreCase, ComparerOf(sentencePiece.PieceScores).Equals(StringComparer.OrdinalIgnoreCase));
                state.PieceScores = sentencePiece.PieceScores.ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal);
                state.TreatWhitespaceAsSpecialToken = sentencePiece.TreatWhitespaceAsSpecialToken;
                break;
            case CharacterTokenizer character when Exactly<CharacterTokenizer>():
                state.Kind = CharacterKind;
                state.Lowercase = character.Lowercase;
                state.IncludeWhitespace = character.IncludeWhitespace;
                break;
            case SentencePieceModelTokenizer model when Exactly<SentencePieceModelTokenizer>():
                state.Kind = SentencePieceModelKind;
                state.Set("model", model.Model.Data);
                state.Set("initialSpecials", model.InitialSpecialTokens);
                state.Set("extraIds", model.ExtraIds);
                state.Set("prependBos", model.PrependBos);
                state.Set("appendEos", model.AppendEos);
                state.Set("addedContents", model.AddedTokens.Select(token => token.Content).ToArray());
                state.Set("addedIds", model.AddedTokens.Select(token => token.Id).ToArray());
                state.Set("addedSpecial", model.AddedTokens.Select(token => token.Special).ToArray());
                break;
            case BpeTokenizer { HasPipeline: false } bpe when Exactly<BpeTokenizer>():
                state.Kind = BpeKind;
                state.Set("left", bpe.Merges.Select(merge => merge.Key.Item1).ToArray());
                state.Set("right", bpe.Merges.Select(merge => merge.Key.Item2).ToArray());
                state.Set("ranks", bpe.Merges.Select(merge => merge.Value).ToArray());
                state.Set("pattern", bpe.Pattern);
                state.Set("byteLevel", bpe.ByteLevel);
                state.Set("wholeTokens", bpe.WholeTokens.ToArray());
                state.Set("addBosToken", bpe.AddBosToken);
                state.Set("bosToken", bpe.BosToken);
                break;
            case UnigramTokenizer { HasPipeline: false } unigram when Exactly<UnigramTokenizer>():
                if (!Known(ComparerOf(unigram.TokenScores))) return Unsupported(ComparerOf(unigram.TokenScores).GetType());
                state.Kind = UnigramKind;
                state.Set(IgnoreCase, ComparerOf(unigram.TokenScores).Equals(StringComparer.OrdinalIgnoreCase));
                state.PieceScores = unigram.TokenScores.ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal);
                state.Set("maxTokenLength", unigram.MaxTokenLength);
                break;
            case CodeTokenizer code when Exactly<CodeTokenizer>() && Record(code.BaseTokenizer) is { IsCustom: false } inner:
                state.Kind = CodeKind;
                state.Set("base", inner);
                state.Set("language", code.Language.ToString());
                state.Set("splitIdentifiers", code.SplitIdentifiers);
                break;
            case MidiTokenizer midi when Exactly<MidiTokenizer>():
                state.Kind = MidiKind;
                state.Set("strategy", midi.Strategy.ToString());
                state.Set("ticksPerBeat", midi.TicksPerBeat);
                state.Set("numVelocityBins", midi.NumVelocityBins);
                break;
            case PhonemeTokenizer phoneme when Exactly<PhonemeTokenizer>():
                var comparer = phoneme.RuleComparer;
                if (!Known(comparer)) return Unsupported(comparer.GetType());
                state.Kind = PhonemeKind;
                state.Set(IgnoreCase, comparer.Equals(StringComparer.OrdinalIgnoreCase));
                state.Set("rules", phoneme.Rules);
                state.Set("phonemes", phoneme.Phonemes.ToString());
                break;
            default:
                return Unsupported(tokenizer.GetType());
        }

        // File and SentencePiece records replay only vocabulary additions made after construction, unless the original
        // entries are gone: then they hold the whole vocabulary.
        var (first, original) = tokenizer switch
        {
            Core.TokenizerBase { Files: { } files } => (files.FirstFreeId, files.VocabularyFingerprint),
            SentencePieceModelTokenizer model => (model.FirstFreeId, model.VocabularyFingerprint),
            _ => (0, 0UL),
        };
        if (first > 0 && Fingerprint(tokenizer.Vocabulary, first) != original)
        {
            state.Set(VocabularyCleared, true);
            first = 0;
        }
        if (state.Kind != CodeKind)
            state.TokenToId = tokenizer.Vocabulary.TokenToId.Where(pair => pair.Value >= first)
                .ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal);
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

        bool Exactly<TTokenizer>() => tokenizer.GetType() == typeof(TTokenizer);
    }

    /// <summary>A number for a vocabulary's entries below <paramref name="end"/>, in any order: it changes when one is missing
    /// or has another id.</summary>
    internal static ulong Fingerprint(IVocabulary vocabulary, int end)
    {
        // FNV-1a over each token and its id.
        const ulong Offset = 14695981039346656037, Prime = 1099511628211;
        ulong total = 0;
        foreach (var entry in vocabulary.TokenToId)
        {
            if (entry.Value >= end) continue;
            ulong hash = Offset;
            unchecked
            {
                foreach (char c in entry.Key) hash = (hash ^ c) * Prime;
                total += (hash ^ (uint)entry.Value) * Prime;
            }
        }
        return total;
    }

    private void Set<TValue>(string name, TValue value) => Settings[name] = JsonConvert.SerializeObject(value);

    private TValue Get<TValue>(string name) =>
        Settings.TryGetValue(name, out var json) && JsonConvert.DeserializeObject<TValue>(json) is { } value
            ? value
            : throw new InvalidDataException($"The saved {Kind} tokenizer has no '{name}'.");

    /// <summary>The record as compressed JSON.</summary>
    public byte[] ToBytes()
    {
        using var target = new MemoryStream();
        using (var gzip = new GZipStream(target, CompressionLevel.Fastest, leaveOpen: true))
        using (var writer = new StreamWriter(gzip, new System.Text.UTF8Encoding(false)))
            Json().Serialize(writer, this);
        return target.ToArray();
    }

    /// <summary>Reads what <see cref="ToBytes"/> wrote.</summary>
    /// <exception cref="InvalidDataException">The bytes hold no tokenizer.</exception>
    public static TokenizerState FromBytes(byte[] bytes)
    {
        try
        {
            using var gzip = new GZipStream(new MemoryStream(bytes), CompressionMode.Decompress);
            using var reader = new JsonTextReader(new StreamReader(gzip, System.Text.Encoding.UTF8));
            return Json().Deserialize<TokenizerState>(reader) ?? throw new InvalidDataException("The saved tokenizer is empty.");
        }
        catch (JsonException error)
        {
            throw new InvalidDataException("The saved tokenizer is damaged.", error);
        }
    }

    // Plain data only: no type names are written or followed.
    private static JsonSerializer Json() => JsonSerializer.Create(new JsonSerializerSettings { TypeNameHandling = TypeNameHandling.None });

    /// <summary>Rebuilds the recorded tokenizer.</summary>
    /// <exception cref="InvalidOperationException">The record names no supported tokenizer type.</exception>
    public ITokenizer ToTokenizer()
    {
        try { return Rebuild(); }
        catch (Exception ex) when (ex is JsonException or FormatException or ArgumentException)
        {
            throw new InvalidDataException($"The saved {Kind} tokenizer is damaged.", ex);
        }
    }

    private ITokenizer Rebuild()
    {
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
        Vocabulary.Vocabulary Words() => new(new Dictionary<string, int>(TokenToId, StringComparer.Ordinal), VocabularyUnkToken);
        Dictionary<string, double> Scores() => new(PieceScores, IgnoresCase() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);
        switch (Kind)
        {
            case FilesKind:
                return FromFiles(specials);
            case WordPieceKind:
                return new WordPieceTokenizer(Words(), specials, ContinuingSubwordPrefix, MaxInputCharsPerWord, Lowercase, StripAccents);
            case SentencePieceKind:
                return new SentencePieceTokenizer(Words(), Scores(), specials, TreatWhitespaceAsSpecialToken);
            case CharacterKind:
                return new CharacterTokenizer(Words(), specials, Lowercase, IncludeWhitespace);
            case SentencePieceModelKind:
                int[] ids = Get<int[]>("addedIds");
                bool[] special = Get<bool[]>("addedSpecial");
                string[] contents = Get<string[]>("addedContents");
                if (contents.Length != ids.Length || ids.Length != special.Length || contents.Any(content => content is null))
                    throw new InvalidDataException("The saved SentencePiece added-token arrays are inconsistent.");
                var initial = Settings.ContainsKey("initialSpecials") ? Get<SpecialTokens>("initialSpecials") : specials;
                var model = new SentencePieceModelTokenizer(new SentencePieceModel(Get<byte[]>("model")), initial, Get<int>("extraIds"),
                    Get<bool>("prependBos"), Get<bool>("appendEos"),
                    contents.Select((content, i) => new SentencePieceAddedToken(content, ids[i], special[i])).ToList());
                return RestoreChanges(model, specials);
            case BpeKind:
                string[] right = Get<string[]>("right");
                int[] ranks = Get<int[]>("ranks");
                string[] left = Get<string[]>("left");
                if (left.Length != right.Length || left.Length != ranks.Length || left.Any(x => x is null) || right.Any(x => x is null))
                    throw new InvalidDataException("The saved BPE merge arrays are inconsistent.");
                if (!Settings.TryGetValue("bosToken", out var bosToken) || string.IsNullOrWhiteSpace(bosToken))
                    throw new InvalidDataException("The saved BPE tokenizer has no 'bosToken'.");
                var merges = left.Select((piece, i) => (Pair: (piece, right[i]), Rank: ranks[i])).ToDictionary(m => m.Pair, m => m.Rank);
                return new BpeTokenizer(Words(), merges, specials, Get<string>("pattern"), Get<bool>("byteLevel"), Get<string[]>("wholeTokens"),
                    Get<bool>("addBosToken"), JsonConvert.DeserializeObject<string>(bosToken));
            case UnigramKind:
                return new UnigramTokenizer(Words(), Scores(), specials, Get<int>("maxTokenLength"));
            case CodeKind:
                return new CodeTokenizer(Get<TokenizerState>("base").ToTokenizer(), Named<ProgrammingLanguage>("language"), Get<bool>("splitIdentifiers"));
            case MidiKind:
                return new MidiTokenizer(Words(), specials, Named<MidiTokenizer.TokenizationStrategy>("strategy"), Get<int>("ticksPerBeat"),
                    Get<int>("numVelocityBins"));
            case PhonemeKind:
                var rules = Get<Dictionary<string, string>>("rules");
                if (IgnoresCase())
                    rules = new Dictionary<string, string>(rules, StringComparer.OrdinalIgnoreCase);
                return new PhonemeTokenizer(Words(), rules, specials, Named<PhonemeTokenizer.PhonemeSet>("phonemes"));
            default:
                throw new InvalidOperationException($"The saved tokenizer has an unknown kind '{Kind}'.");
        }
    }

    private bool IgnoresCase() => Settings.ContainsKey(IgnoreCase) && Get<bool>(IgnoreCase);

    private ITokenizer FromFiles(SpecialTokens specials)
    {
        var tokenizer = HuggingFaceTokenizerLoader.Load(new TokenizerFiles(
            Files.ToDictionary(pair => pair.Key, pair => Convert.FromBase64String(pair.Value), StringComparer.Ordinal)));
        return RestoreChanges(tokenizer, specials);
    }

    private ITokenizer RestoreChanges(ITokenizer tokenizer, SpecialTokens specials)
    {
        var current = tokenizer.SpecialTokens;
        current.UnkToken = specials.UnkToken;
        current.PadToken = specials.PadToken;
        current.ClsToken = specials.ClsToken;
        current.SepToken = specials.SepToken;
        current.MaskToken = specials.MaskToken;
        current.BosToken = specials.BosToken;
        current.EosToken = specials.EosToken;
        current.AdditionalSpecialTokens = specials.AdditionalSpecialTokens;
        if (Settings.ContainsKey(VocabularyCleared) && Get<bool>(VocabularyCleared)) tokenizer.Vocabulary.Clear();
        foreach (var added in TokenToId.OrderBy(pair => pair.Value))
            if (tokenizer.Vocabulary.AddToken(added.Key) != added.Value)
                throw new InvalidDataException($"The token '{added.Key}' added to the saved tokenizer does not get its id {added.Value} back.");
        return tokenizer;
    }

    private TEnum Named<TEnum>(string name) where TEnum : struct =>
        Enum.TryParse(Get<string>(name), out TEnum value) && Enum.IsDefined(typeof(TEnum), value)
            ? value
            : throw new InvalidDataException($"The saved {Kind} tokenizer has an unknown {name}.");
}
