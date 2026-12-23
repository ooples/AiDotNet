using AiDotNet.Serialization;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serialization;

/// <summary>Settings that look like secrets are recognized, and ordinary ones that contain such a word are not.</summary>
public class SecretSettingsTests
{
    /// <summary>A setting that merely contains such a word is an ordinary setting and stays.</summary>
    [Theory]
    [InlineData("KeyMetric", false)]
    [InlineData("TokenCount", false)]
    [InlineData("MaxTokens", false)]
    [InlineData("SilenceTokens", false)]
    [InlineData("Author", false)]
    [InlineData("monkey", false)]
    [InlineData("connection", false)]
    [InlineData("WatermarkKey", true)]
    [InlineData("ApiKey", true)]
    [InlineData("API_KEY_2", true)]
    [InlineData("accessKeyId", true)]
    [InlineData("db-password", true)]
    [InlineData("ConnectionString", true)]
    public void Only_names_of_secrets_are_left_out(string name, bool leftOut) =>
        Assert.Equal(leftOut, SecretSettings.LooksLikeSecretName(name));

    [Theory]
    [InlineData("the key metric is the token count", false)]
    [InlineData("bearer of good news for everyone", false)]
    [InlineData("eos_token=</s>;max_token=128", false)]
    [InlineData("token=word", false)]
    [InlineData("design=flat", false)]
    [InlineData("sk-learn", false)]
    [InlineData("https://host.example/models?page=2", false)]
    [InlineData("reset your password in the portal", false)]
    [InlineData("Server=db;Password=example", true)]
    [InlineData("https://name@host.example/models", true)]
    public void Only_values_that_are_secrets_are_left_out(string value, bool leftOut) =>
        Assert.Equal(leftOut, SecretSettings.LooksLikeSecret(value));
}
