using System.Linq;
using AiDotNet.ProgramSynthesis.Enums;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.CodeTokenization;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.ProgramSynthesis.Tokenization;

/// <summary>
/// Creates safe, code-aware default tokenizers for <see cref="ProgramLanguage"/> values.
/// </summary>
public static class ProgramSynthesisTokenizerFactory
{
    public static ITokenizer CreateDefault(ProgramLanguage language, bool splitIdentifiers = true)
    {
        // Printable ASCII plus tab, newline and carriage return: code layout is part of the program (Python
        // indentation, line comments), and the code tokenizer now keeps every character, so the character
        // vocabulary must be able to say each of them rather than collapse them to [UNK].
        var specialTokens = SpecialTokens.Bert();
        var vocabulary = new AiDotNet.Tokenization.Vocabulary.Vocabulary(specialTokens.UnkToken);
        vocabulary.AddTokens(specialTokens.GetAllSpecialTokens());
        vocabulary.AddTokens(Enumerable.Range(32, 95).Select(i => ((char)i).ToString()));
        // Appended after the printable range so every id CreateAscii assigned is unchanged.
        vocabulary.AddTokens(new[] { "\t", "\n", "\r" });
        var baseTokenizer = new CharacterTokenizer(vocabulary, specialTokens, lowercase: false, includeWhitespace: true);

        var codeLanguage = language switch
        {
            ProgramLanguage.CSharp => ProgrammingLanguage.CSharp,
            ProgramLanguage.Python => ProgrammingLanguage.Python,
            ProgramLanguage.Java => ProgrammingLanguage.Java,
            ProgramLanguage.JavaScript => ProgrammingLanguage.JavaScript,
            ProgramLanguage.TypeScript => ProgrammingLanguage.TypeScript,
            ProgramLanguage.C => ProgrammingLanguage.C,
            ProgramLanguage.CPlusPlus => ProgrammingLanguage.Cpp,
            ProgramLanguage.Go => ProgrammingLanguage.Go,
            ProgramLanguage.Rust => ProgrammingLanguage.Rust,
            ProgramLanguage.SQL => ProgrammingLanguage.SQL,
            _ => ProgrammingLanguage.Generic
        };

        return new CodeTokenizer(baseTokenizer, codeLanguage, splitIdentifiers: splitIdentifiers);
    }
}

