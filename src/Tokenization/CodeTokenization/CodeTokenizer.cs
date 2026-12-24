using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.Tokenization.CodeTokenization
{
    /// <summary>
    /// Code-aware tokenizer that handles programming language constructs.
    /// Supports identifier splitting, keyword recognition, and language-specific patterns.
    /// </summary>
    public class CodeTokenizer : TokenizerBase
    {
        private static readonly TimeSpan RegexTimeout = TimeSpan.FromSeconds(1);
        private readonly HashSet<string> _keywords;
        private readonly ITokenizer _baseTokenizer;
        private readonly bool _splitIdentifiers;
        private readonly ProgrammingLanguage _language;

        /// <summary>
        /// Creates a new code tokenizer.
        /// </summary>
        /// <param name="baseTokenizer">The base tokenizer to use for subword tokenization.</param>
        /// <param name="language">The programming language.</param>
        /// <param name="splitIdentifiers">Whether to split identifiers (camelCase, snake_case).</param>
        public CodeTokenizer(
            ITokenizer baseTokenizer,
            ProgrammingLanguage language = ProgrammingLanguage.Generic,
            bool splitIdentifiers = true)
            : base(baseTokenizer?.Vocabulary ?? throw new ArgumentNullException(nameof(baseTokenizer)),
                   baseTokenizer.SpecialTokens)
        {
            _baseTokenizer = baseTokenizer;
            _language = language;
            _splitIdentifiers = splitIdentifiers;
            _keywords = GetLanguageKeywords(language);
        }

        // What a saved model records to build the same tokenizer.
        internal ITokenizer BaseTokenizer => _baseTokenizer;
        internal ProgrammingLanguage Language => _language;
        internal bool SplitIdentifiers => _splitIdentifiers;

        /// <summary>
        /// Gets keywords for a programming language.
        /// </summary>
        private static HashSet<string> GetLanguageKeywords(ProgrammingLanguage language)
        {
            return language switch
            {
                ProgrammingLanguage.CSharp => new HashSet<string>
                {
                    "abstract", "as", "base", "bool", "break", "byte", "case", "catch", "char", "checked",
                    "class", "const", "continue", "decimal", "default", "delegate", "do", "double", "else",
                    "enum", "event", "explicit", "extern", "false", "finally", "fixed", "float", "for",
                    "foreach", "goto", "if", "implicit", "in", "int", "interface", "internal", "is", "lock",
                    "long", "namespace", "new", "null", "object", "operator", "out", "override", "params",
                    "private", "protected", "public", "readonly", "ref", "return", "sbyte", "sealed", "short",
                    "sizeof", "stackalloc", "static", "string", "struct", "switch", "this", "throw", "true",
                    "try", "typeof", "uint", "ulong", "unchecked", "unsafe", "ushort", "using", "virtual",
                    "void", "volatile", "while", "async", "await", "var", "dynamic"
                },
                ProgrammingLanguage.Python => new HashSet<string>
                {
                    "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del",
                    "elif", "else", "except", "False", "finally", "for", "from", "global", "if", "import",
                    "in", "is", "lambda", "None", "nonlocal", "not", "or", "pass", "raise", "return",
                    "True", "try", "while", "with", "yield"
                },
                ProgrammingLanguage.Java => new HashSet<string>
                {
                    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class",
                    "const", "continue", "default", "do", "double", "else", "enum", "extends", "final",
                    "finally", "float", "for", "goto", "if", "implements", "import", "instanceof", "int",
                    "interface", "long", "native", "new", "package", "private", "protected", "public",
                    "return", "short", "static", "strictfp", "super", "switch", "synchronized", "this",
                    "throw", "throws", "transient", "try", "void", "volatile", "while"
                },
                ProgrammingLanguage.JavaScript => new HashSet<string>
                {
                    "async", "await", "break", "case", "catch", "class", "const", "continue", "debugger",
                    "default", "delete", "do", "else", "export", "extends", "false", "finally", "for",
                    "function", "if", "import", "in", "instanceof", "let", "new", "null", "return", "super",
                    "switch", "this", "throw", "true", "try", "typeof", "var", "void", "while", "with", "yield"
                },
                ProgrammingLanguage.TypeScript => new HashSet<string>
                {
                    // JavaScript keywords
                    "async", "await", "break", "case", "catch", "class", "const", "continue", "debugger",
                    "default", "delete", "do", "else", "export", "extends", "false", "finally", "for",
                    "function", "if", "import", "in", "instanceof", "let", "new", "null", "return", "super",
                    "switch", "this", "throw", "true", "try", "typeof", "var", "void", "while", "with", "yield",
                    // TypeScript-specific keywords
                    "abstract", "any", "as", "asserts", "bigint", "boolean", "declare", "enum", "implements",
                    "infer", "interface", "is", "keyof", "module", "namespace", "never", "number", "object",
                    "override", "private", "protected", "public", "readonly", "require", "static", "string",
                     "symbol", "type", "undefined", "unique", "unknown"
                },
                ProgrammingLanguage.C => new HashSet<string>
                {
                    "auto", "break", "case", "char", "const", "continue", "default", "do", "double", "else",
                    "enum", "extern", "float", "for", "goto", "if", "inline", "int", "long", "register",
                    "restrict", "return", "short", "signed", "sizeof", "static", "struct", "switch",
                    "typedef", "union", "unsigned", "void", "volatile", "while", "_Bool", "_Complex", "_Imaginary"
                },
                ProgrammingLanguage.Cpp => new HashSet<string>
                {
                    "alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break",
                    "case", "catch", "char", "char16_t", "char32_t", "class", "compl", "const", "constexpr",
                    "const_cast", "continue", "decltype", "default", "delete", "do", "double", "dynamic_cast",
                    "else", "enum", "explicit", "export", "extern", "false", "float", "for", "friend", "goto",
                    "if", "inline", "int", "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq",
                    "nullptr", "operator", "or", "or_eq", "private", "protected", "public", "register",
                    "reinterpret_cast", "return", "short", "signed", "sizeof", "static", "static_assert",
                    "static_cast", "struct", "switch", "template", "this", "thread_local", "throw", "true",
                    "try", "typedef", "typeid", "typename", "union", "unsigned", "using", "virtual", "void",
                    "volatile", "wchar_t", "while", "xor", "xor_eq"
                },
                ProgrammingLanguage.Go => new HashSet<string>
                {
                    "break", "default", "func", "interface", "select", "case", "defer", "go", "map", "struct",
                    "chan", "else", "goto", "package", "switch", "const", "fallthrough", "if", "range", "type",
                    "continue", "for", "import", "return", "var"
                },
                ProgrammingLanguage.Rust => new HashSet<string>
                {
                    "as", "break", "const", "continue", "crate", "else", "enum", "extern", "false", "fn",
                    "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref",
                    "return", "self", "Self", "static", "struct", "super", "trait", "true", "type", "unsafe",
                    "use", "where", "while", "async", "await", "dyn", "union"
                },
                ProgrammingLanguage.SQL => new HashSet<string>(StringComparer.OrdinalIgnoreCase)
                {
                    "select", "from", "where", "join", "inner", "left", "right", "full", "outer", "cross", "on",
                    "group", "by", "order", "having", "limit", "offset", "fetch", "first", "rows", "only",
                    "insert", "into", "values", "update", "set", "delete",
                    "create", "table", "alter", "drop", "index", "view",
                    "distinct", "as", "and", "or", "not", "null", "is", "in", "exists", "between", "like",
                    "union", "all", "case", "when", "then", "else", "end",
                    "count", "sum", "avg", "min", "max", "group_concat"
                },
                _ => new HashSet<string>()
            };
        }

        /// <summary>
        /// Encodes code into a tokenization result with best-effort character offsets.
        /// </summary>
        public override TokenizationResult Encode(string text, EncodingOptions? options = null)
        {
            // Empty code still gets its [CLS] / [SEP] (and padding), as the base tokenizer and Hugging Face encode "".
            if (text is null)
                return new TokenizationResult();

            options ??= new EncodingOptions();

            var tokens = new List<string>();
            var offsets = new List<(int Start, int End)>();

            // Pre-process code: split by code structure (with offsets)
            var codeTokens = PreTokenizeCodeWithOffsets(text);

            foreach (var (codeToken, start, end) in codeTokens)
            {
                foreach (var (piece, pieceStart, pieceEnd) in SplitCodeToken(codeToken, start))
                {
                    if (IsWholeVocabularyToken(piece))
                    {
                        tokens.Add(piece);
                        offsets.Add((pieceStart, pieceEnd));
                        continue;
                    }

                    foreach (var subToken in _baseTokenizer.Tokenize(piece))
                    {
                        tokens.Add(subToken);
                        offsets.Add((pieceStart, pieceEnd));
                    }
                }
            }

            // Truncate BEFORE adding special tokens to preserve them
            if (options.Truncation && options.MaxLength.HasValue)
            {
                // Reserve exactly the special tokens added below ([CLS] and [SEP] when configured).
                var reservedSpace = options.AddSpecialTokens
                    ? (string.IsNullOrEmpty(SpecialTokens.ClsToken) ? 0 : 1) + (string.IsNullOrEmpty(SpecialTokens.SepToken) ? 0 : 1)
                    : 0;
                var maxContentLength = options.MaxLength.Value - reservedSpace;
                if (maxContentLength < 0)
                    throw new ArgumentException(
                        $"MaxLength {options.MaxLength.Value} is smaller than the {reservedSpace} special tokens this "
                        + "tokenizer adds; raise MaxLength or set AddSpecialTokens = false.",
                        nameof(options));

                if (tokens.Count > maxContentLength)
                {
                    if (options.TruncationSide == "left")
                    {
                        tokens = tokens.Skip(tokens.Count - maxContentLength).ToList();
                        offsets = offsets.Skip(offsets.Count - maxContentLength).ToList();
                    }
                    else
                    {
                        tokens = tokens.Take(maxContentLength).ToList();
                        offsets = offsets.Take(maxContentLength).ToList();
                    }
                }
            }

            // Add special tokens if requested (after truncation to preserve them)
            if (options.AddSpecialTokens)
            {
                if (!string.IsNullOrEmpty(SpecialTokens.ClsToken))
                {
                    tokens.Insert(0, SpecialTokens.ClsToken);
                    offsets.Insert(0, (0, 0));
                }

                if (!string.IsNullOrEmpty(SpecialTokens.SepToken))
                {
                    tokens.Add(SpecialTokens.SepToken);
                    offsets.Add((0, 0));
                }
            }

            var tokenIds = ConvertTokensToIds(tokens);
            var attentionMask = Enumerable.Repeat(1, tokenIds.Count).ToList();

            // Pad if necessary
            if (options.Padding && options.MaxLength.HasValue)
            {
                var paddingLength = options.MaxLength.Value - tokenIds.Count;
                if (paddingLength > 0)
                {
                    var padTokenId = Vocabulary.GetTokenId(SpecialTokens.PadToken);
                    var padding = Enumerable.Repeat(padTokenId, paddingLength).ToList();
                    var paddingTokens = Enumerable.Repeat(SpecialTokens.PadToken, paddingLength).ToList();
                    var paddingMask = Enumerable.Repeat(0, paddingLength).ToList();
                    var paddingOffsets = Enumerable.Repeat((0, 0), paddingLength).ToList();

                    if (options.PaddingSide == "right")
                    {
                        tokenIds.AddRange(padding);
                        tokens.AddRange(paddingTokens);
                        attentionMask.AddRange(paddingMask);
                        offsets.AddRange(paddingOffsets);
                    }
                    else
                    {
                        tokenIds.InsertRange(0, padding);
                        tokens.InsertRange(0, paddingTokens);
                        attentionMask.InsertRange(0, paddingMask);
                        offsets.InsertRange(0, paddingOffsets);
                    }
                }
            }

            var result = new TokenizationResult
            {
                Tokens = tokens,
                TokenIds = tokenIds,
                AttentionMask = options.ReturnAttentionMask ? attentionMask : new List<int>(),
                Offsets = offsets
            };

            if (options.ReturnTokenTypeIds)
            {
                result.TokenTypeIds = Enumerable.Repeat(0, tokenIds.Count).ToList();
            }

            if (options.ReturnPositionIds)
            {
                result.PositionIds = Enumerable.Range(0, tokenIds.Count).ToList();
            }

            return result;
        }

        /// <summary>
        /// Tokenizes code with language-aware handling.
        /// </summary>
        public override List<string> Tokenize(string text)
        {
            if (string.IsNullOrEmpty(text))
                return new List<string>();

            var tokens = new List<string>();
            foreach (var (codeToken, start, _) in PreTokenizeCodeWithOffsets(text))
            {
                foreach (var (piece, _, _) in SplitCodeToken(codeToken, start))
                {
                    if (IsWholeVocabularyToken(piece))
                        tokens.Add(piece);
                    else
                        tokens.AddRange(_baseTokenizer.Tokenize(piece));
                }
            }

            return tokens;
        }

        /// <summary>
        /// The code-structure pieces of <paramref name="code"/> with their character offsets. The pieces cover
        /// every character in order (strings, comments, identifiers, numbers, operators, delimiters, whitespace
        /// runs, and any other single character), so the encoding is lossless.
        /// </summary>
        /// <remarks>
        /// The previous pattern had no alternative for <c>:</c>, <c>@</c>, <c>?</c>, <c>$</c>, <c>\</c>, backtick
        /// and others, and dropped whitespace, and unmatched characters were skipped silently, so
        /// <c>if a: return b</c> and <c>if a return b</c> encoded identically (#3009).
        /// </remarks>
        private List<(string Token, int Start, int End)> PreTokenizeCodeWithOffsets(string code)
        {
            var tokens = new List<(string, int, int)>();
            foreach (Match match in CodePattern.Matches(code))
            {
                if (match.Length > 0)
                    tokens.Add((match.Value, match.Index, match.Index + match.Length));
            }

            return tokens;
        }

        private static readonly Regex CodePattern = new(@"
                @""(?:""""|[^""])*""|           # C# verbatim strings (@""..."")
                \$""(?:\\.|[^""\\])*""|        # C# interpolated strings ($""..."")
                [rf]?""(?:\\.|[^""\\])*""|      # Python raw/f-strings and double-quoted strings
                '(?:\\.|[^'\\])*'|              # Single-quoted strings
                \#[^\n]*|                       # Python-style single-line comments
                //[^\n]*|                       # C-style single-line comments
                /\*[\s\S]*?\*/|                 # Multi-line comments
                \b[a-zA-Z_][a-zA-Z0-9_]*\b|     # Identifiers
                \b\d+\.?\d*\b|                  # Numbers
                [+\-*/%=<>!&|^~]+|              # Operators
                [{}()\[\];,.]|                  # Delimiters
                \s+|                            # Whitespace runs
                [\s\S]                          # Any other character (:, @, ?, $, \, `, non-ASCII, ...)
            ", RegexOptions.IgnorePatternWhitespace, RegexTimeout);

        /// <summary>
        /// Splits one pre-token into the pieces that are encoded: a keyword or other identifier the vocabulary
        /// holds whole stays whole, an identifier is split into its sub-words when identifier splitting is on,
        /// and anything else is one piece. The pieces always concatenate back to <paramref name="token"/>.
        /// </summary>
        private IEnumerable<(string Piece, int Start, int End)> SplitCodeToken(string token, int start)
        {
            if (_keywords.Contains(token) || !_splitIdentifiers || !IsIdentifier(token) || IsWholeVocabularyToken(token))
            {
                yield return (token, start, start + token.Length);
                yield break;
            }

            foreach (var part in SplitIdentifierWithOffsets(token, start))
                yield return part;
        }

        /// <summary>True when the vocabulary holds <paramref name="token"/> as one multi-character entry.</summary>
        /// <remarks>
        /// Keywords used to be emitted whole whatever the vocabulary held; the default character vocabulary has
        /// no entry for <c>for</c> or <c>while</c>, so every keyword became <c>[UNK]</c> (#3009). A token the
        /// vocabulary lacks goes through the base tokenizer instead (characters for the default one).
        /// </remarks>
        private bool IsWholeVocabularyToken(string token)
            => token.Length > 1 && Vocabulary.ContainsToken(token);

        /// <summary>
        /// Splits an identifier into its sub-words (snake_case separators, camelCase / PascalCase humps, digit runs)
        /// keeping every character: underscores and digits are pieces of their own, so the pieces concatenate back to
        /// the identifier. CodeT5's identifier-aware pre-training tags identifiers but never deletes characters.
        /// </summary>
        private List<(string Token, int Start, int End)> SplitIdentifierWithOffsets(string identifier, int absoluteStart)
        {
            var parts = new List<(string, int, int)>();
            foreach (Match match in IdentifierPartPattern.Matches(identifier))
            {
                if (match.Length > 0)
                    parts.Add((match.Value, absoluteStart + match.Index, absoluteStart + match.Index + match.Length));
            }

            return parts;
        }

        private static readonly Regex IdentifierPartPattern = new(
            @"_+|\d+|[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[\s\S]", RegexOptions.None, RegexTimeout);

        private bool IsIdentifier(string token)
        {
            return Regex.IsMatch(token, @"^[a-zA-Z_][a-zA-Z0-9_]*$", RegexOptions.None, RegexTimeout);
        }

        protected override string CleanupTokens(List<string> tokens)
        {
            return _baseTokenizer.Decode(_baseTokenizer.ConvertTokensToIds(tokens), skipSpecialTokens: true);
        }
    }
}
