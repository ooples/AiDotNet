namespace AiDotNet.TextToSpeech;

/// <summary>How a character-reading text-to-speech model prepares text before it looks its symbols up.</summary>
/// <remarks>
/// <para>These are the cleaners of the Tacotron implementations (keithito/tacotron, MIT). Conversion to ASCII here removes
/// accents through Unicode compatibility decomposition and rewrites the common typographic punctuation; a character it
/// cannot convert stays as it is.</para>
/// <para><b>For Beginners:</b> A model knows only the symbols it was trained on. A cleaner rewrites text such as "Dr. Smith
/// paid $5" as "doctor smith paid five dollars" so that nothing is lost. Use the cleaner the model was trained with.</para>
/// </remarks>
public enum TextCleaner
{
    /// <summary>The text as it is.</summary>
    None = 0,

    /// <summary>Lower case, with every run of white space as one space.</summary>
    Basic = 1,

    /// <summary>Conversion to ASCII, then <see cref="Basic"/>. For languages other than English.</summary>
    Transliteration = 2,

    /// <summary>Conversion to ASCII, lower case, English numbers and abbreviations in words, single spaces.</summary>
    English = 3,
}
